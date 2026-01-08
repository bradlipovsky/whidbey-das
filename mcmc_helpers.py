from scholte import pysurf96
from functools import partial
from pathlib import Path
import numpy as np
import emcee
import pickle

def _worker(f_obs, k_obs,
            h, vp, rho, vs_template,
            nsteps, sigma_noise,
            outfile, kw):
    return run_mcmc_segment(
        f_obs, k_obs,
        h, vp, rho,
        vs_template,
        nsteps       = nsteps,
        sigma_noise  = sigma_noise,
        outfile      = outfile,
        **kw
    )

# ---------------------------------------------------------------------
# 1.  MCMC for ONE segment
# ---------------------------------------------------------------------

def to_loas(obj):
    """
    Convert *anything* that pysurf96 or your data loader hands back into a
    **L**ist **O**f **A**rrays **S**hape = (n_modes,) where each item is
    a 1‑D ndarray of floats.
    """
    # Case 1 – already a NumPy array ⇒ wrap
    if isinstance(obj, np.ndarray):
        return [obj.astype(float)]

    # Case 2 – list/tuple     (ragged or not)
    if isinstance(obj, (list, tuple)):
        out = []
        for item in obj:
            out.extend(to_loas(item))        # recurse & flatten one level
        return out

    raise TypeError(f"Cannot convert type {type(obj)} into list‑of‑arrays")

def l2_misfit(model_f, model_k, obs_f, obs_k):
    """
    RMS L2 misfit between ragged lists of curves.
    All inputs may be ndarray *or* list/tuple of ndarrays.
    """
    model_f = to_loas(model_f)
    model_k = to_loas(model_k)
    obs_f   = to_loas(obs_f)
    obs_k   = to_loas(obs_k)

    total_ssq = 0.0
    n_total   = 0

    # zip → iterate over the minimum length; that is on purpose because you
    # may have fewer observed modes than the model produces (or vice‑versa)
    for f_mod, k_mod, f_obs, k_obs in zip(model_f, model_k, obs_f, obs_k):

        # ------- identical to the version you tested earlier -------------
        valid = (~np.isnan(f_obs)) & (~np.isnan(k_obs))
        if not np.any(valid):
            continue
        f_obs_valid, k_obs_valid = f_obs[valid], k_obs[valid]

        order        = np.argsort(f_mod)
        f_mod_sorted = f_mod[order]
        k_mod_sorted = k_mod[order]

        inside = (f_obs_valid >= f_mod_sorted.min()) & (f_obs_valid <= f_mod_sorted.max())
        if not np.any(inside):
            continue

        f_use, k_obs_use = f_obs_valid[inside], k_obs_valid[inside]
        k_mod_use        = np.interp(f_use, f_mod_sorted, k_mod_sorted)

        total_ssq += np.sum((k_mod_use - k_obs_use)**2)
        n_total   += k_mod_use.size
    # --------------------------------------------------------------------

    return np.sqrt(total_ssq / n_total) if n_total else np.nan

def run_mcmc_segment(
    f_obs_sets, k_obs_sets,
    h, vp, rho,
    vs_template,
    nsteps      = 20,
    sigma_noise = 1.0,
    outfile     = None,
    thin        = 10,
    nwalker_mul = 4,
    spread_frac = 0.05,
    random_state=None,
):
    """
    Run an emcee inversion for a single (f,k) observation set and save
    the flattened posterior samples to `outfile` (.pkl).

    Returns
    -------
    flat_samples : ndarray  (n_draws, ndim)
    """
    rng = np.random.default_rng(random_state)

    # ----- log-prob wrapper --------------------------------------------------
    def log_prior(vs_trial):
        if np.any((vs_trial < 0.01) | (vs_trial > 4.0)):
            return -np.inf
        if np.any(np.diff(vs_trial) < 0):    # enforce monotonic Vs
            return -np.inf
        return 0.0

    def forward_dispersion(vs_trial, h, vp, rho,
                           obs_f, obs_k):
        vs_full     = vs_template.copy()
        vs_full[1:] = vs_trial
        f_syn, k_syn = pysurf96(tuple(h),
                                       tuple(vp),
                                       tuple(vs_full),
                                       tuple(rho))
        return l2_misfit(f_syn, k_syn, obs_f, obs_k)

    def log_likelihood(vs_trial, h, vp, rho,
                       obs_f, obs_k):
        ssq = forward_dispersion(vs_trial, h, vp, rho,
                                 obs_f, obs_k)**2
        return -0.5 * (ssq / sigma_noise**2
                       + np.log(2*np.pi*sigma_noise**2))

    def log_probability(vs_trial, h, vp, rho, obs_f, obs_k):
        lp = log_prior(vs_trial)
        if not np.isfinite(lp):
            return -np.inf

        ll = log_likelihood(vs_trial, h, vp, rho, obs_f, obs_k)
        if not np.isfinite(ll):
            return -np.inf

        # print(lp + ll)
        return lp + ll          # ← include both terms


    log_prob = partial(log_probability,
                       h=h, vp=vp, rho=rho,
                       obs_f=f_obs_sets,
                       obs_k=k_obs_sets)

    # ----- ensemble initialisation ------------------------------------------
    p0_centre = vs_template[1:]                  # 9 free params
    ndim      = p0_centre.size
    nwalkers  = nwalker_mul * ndim
    spread    = spread_frac * p0_centre

    p0 = p0_centre + spread * rng.standard_normal((nwalkers, ndim))
    for j in range(nwalkers):                    # enforce priors
        while not np.isfinite(log_prior(p0[j])):
            p0[j] = p0_centre + spread * rng.standard_normal(ndim)

    # ----- run sampler ------------------------------------------------------
    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob)
    sampler.run_mcmc(p0, nsteps, progress=True)

    burnin       = nsteps // 2
    flat_samples = sampler.get_chain(discard=burnin,
                                     thin=thin,
                                     flat=True)

    # ----- persist ----------------------------------------------------------
    if outfile is None:
        ts        = dt.datetime.now().strftime('%Y%m%dT%H%M%S')
        outfile   = f"segment_samples_{ts}.pkl"
    outfile = Path(outfile).with_suffix('.pkl')

    with outfile.open("wb") as fh:
        pickle.dump(
            {"flat_samples": flat_samples,
             "meta": {"nsteps": nsteps,
                      "nwalkers": nwalkers,
                      "thin": thin,
                      "sigma_noise": sigma_noise,
                      "acceptance_fraction": sampler.acceptance_fraction.mean()}},
            fh,
            protocol=pickle.HIGHEST_PROTOCOL
        )
    print(f"✓ Saved {flat_samples.shape[0]:,} samples to {outfile}")
    return flat_samples

def invert_all_segments(
    f_list, k_list,
    h, vp, rho,
    vs_template,
    nsteps      = 20,
    outdir      = "mcmc_results",
    **kwargs,                   # forwarded to run_mcmc_segment
):
    """
    Loop through every cable segment, launch MCMC, and save each result
    as  <outdir>/segment_<idx>.pkl  (0-based index).
    """
    outdir = Path(outdir)
    outdir.mkdir(exist_ok=True)

    all_files = []
    for idx, (f_obs, k_obs) in enumerate(zip(f_list, k_list)):
        print(f"\n--- Segment {idx} of {len(f_list)} ---")
        outfile = outdir / f"segment_{idx}.pkl"
        run_mcmc_segment(f_obs, k_obs,
                         h, vp, rho,
                         vs_template,
                         nsteps=nsteps,
                         outfile=outfile,
                         **kwargs)
        all_files.append(outfile)

    print("\nAll segments finished.")
    return all_files