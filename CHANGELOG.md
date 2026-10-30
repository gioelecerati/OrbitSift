# Changelog

## Unreleased

### Performance

- `benchmarks/run.py`: offline benchmark on cached NSC DR2 data (quickstart tile, 2014 QX441) that also
  checks every output bit for bit against golden files.

## 0.1.0 (unreleased)

First version, distilled from research scripts used on NSC DR2 and archival DECam data.

- `catalog`: NSC DR2 single-night objects and exposures via Data Lab TAP, rate-limited, retried, cached.
- `link`: Bernstein & Khushalani linking with exact parallax, seeds within `dtmax` days and orbit extension.
- `vet`: missing-night, cosmic-ray, trail, intra-night, static-source and Kepler vetoes; JPL sb_ident lookup.
- `orbit`: barycentric two-body fit from any MPC site, covariance, ranging / linear samples, elements.
- `precovery`: NSC DR2 search inside the orbit cloud with refit and companion growth.
- `images`: archive CCD search and download, TPV WCS, Gaia-tied forced PSF photometry, static check, montage.
- `dynamics`: Sun + giants N-body clones and Neptune-Trojan libration classes.
- `ades`: ADES PSV reader/writer and the MPC validator (no submission).
- CLI: `fetch`, `link`, `vet`, `run`, `fit`, `precover`, `forced`, `libration`, `export-ades`.
