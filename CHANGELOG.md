# Changelog

All notable changes to Detectability. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project uses [semantic versioning](https://semver.org/). Each release is archived on Zenodo with its own DOI;
the concept DOI [10.5281/zenodo.23931815](https://doi.org/10.5281/zenodo.23931815) always resolves to the latest.

## [0.10.0] - 2026-12-26

DOI [10.5281/zenodo.25666010](https://doi.org/10.5281/zenodo.25666010)

### Changed
- **The `gradient` result of a fluxgate gradiometer changes.** Each sensor of a fluxgate gradiometer reads the
  vertical component of the field, not its intensity, and the reading is now modelled that way for the three fluxgate
  presets (Bartington Grad601, Sensys FGM650, Foerster FEREX 4.034). Until 0.9.0 every gradiometer was modelled as the
  difference of two total-field anomalies, which is right only for scalar sensors (the GEM GSM-19G, unchanged). The two
  readings are the same where the main field is vertical and differ elsewhere. For a compact body under a line to
  magnetic north the fluxgate peak is about 6 % larger at an inclination of 68° (the depth limit about 2 % deeper) and
  about 30 % larger at 45°; on the magnetic equator it is about 9 % smaller. For a dyke it depends on the shape and
  the line: at 58°, over 24 dykes (top 0.5–5 m, width 0.5–5 m) and three line directions, it ran from 12 % smaller to
  19 % larger. Results for `gravity`, `magnetic`, `gpr` and `ert` do not change.

### Added
- `component` on every model of `magnetics` (`"total"`, the default, or `"vertical"`): the direction the anomalous
  field is read along. `"vertical"` is the downward component, an exact projection; the magnetisation is unchanged.
  `magnetics.projection()` and `magnetics.COMPONENTS`.
- `Instrument.component` says what a preset's sensors read, with the data sheets it is taken from in `detect.py`.
- `Survey.gradiometer_component` overrides it, and sets it for a gradiometer that is not a preset (default there:
  `"total"`, as before). The result says which reading was used: in its assumptions, in `details`
  (`component`, `baseline`) and in `summary()`.
- Validation: the fluxgate gradiometer reading of a sphere in a field inclined 62° against the closed-form vertical
  field of an inclined dipole (1.6e-13 %).
- Tests: the vertical component equals the total-field anomaly at the pole for all eight models and differs away from
  it; the sphere against its closed form; prism against dipole, thin cylinder against pole pair and horizontal
  cylinder against polygon, each pair sharing no code.

### Fixed
- A copy of the library carried inside another program under another package name (as in the QGIS plugin) finds its
  IGRF-14 coefficients and its validation reference files. Up to 0.9.0 they were looked up in a package called
  `detectability`, so such a copy failed or read the files of a separately installed library.

## [0.9.0] - 2026-11-18

DOI [10.5281/zenodo.24327334](https://doi.org/10.5281/zenodo.24327334)

### Added
- `Survey.line_spacing` (m between parallel survey lines, which run along `profile_azimuth`). Given, a compact target
  (`sphere`, `vertical_cylinder`, `prism`) is assessed for gravity, magnetic and gradient where the survey reads
  least between two lines, on the line that reads most there, instead of on a profile through the target. The place
  is searched for, not taken as the midpoint: a magnetic anomaly is displaced from its source. The peak,
  signal-to-noise ratio, verdict, width and profile of the result are those of that line; the new assessment fields
  `line_spacing`, `line_offset`, `peak_over_target` and `peak_best_line` say what they are measured against, and the
  assumptions state it in words. A 2D target reads the same on every line and the result says so; GPR and ERT
  results say the spacing was not applied. **Without a `line_spacing` no result changes.**
- `spacing_limit()` and `SpacingLimit`: the widest line spacing at which a method still reaches the threshold for a
  target between two lines; the companion of `depth_limit()`, which now honours a `line_spacing` on the survey.
- `offset` on `magnetics.sphere`, `magnetics.prism` and `magnetics.vertical_cylinder`: the profile moved sideways, as
  `magnetics.pole_pair` already had. No new formula: the shapes were computed in three dimensions with the
  across-line coordinate fixed at zero.
- Every result that uses a line spacing carries the sentence that it is the worst case of an ideal survey (straight,
  evenly spaced lines, constant height, flat ground) and that the one published line-thinning measurement found
  (Wang et al., 2026, doi:10.1021/acs.est.6c02007) recovered less than the calculation gives at every spacing.
  The comparison is a test (`tests/test_line_spacing.py`): a consistency check on one well, not a validation.
- Tests: the offset against a profile turned through a right angle and against the independent pole-pair code; the
  gravity worst case at the midpoint in closed form; wider lines never read more; `spacing_limit()` brackets its
  threshold.

### Changed
- `CITATION.cff` abstract and the opening of the README name all five methods (gravity, magnetics, magnetic gradient,
  GPR, ERT); they still read as if the library covered gravity and magnetics only. No change to the code.

## [0.8.0] - 2026-11-15

DOI [10.5281/zenodo.24233562](https://doi.org/10.5281/zenodo.24233562)

### Added
- `magnetics.pole_pair()`: the total-field anomaly of a vertical steel casing modelled as a pair of magnetic poles,
  from its pole strength in A m, the depth of its upper pole and the separation of the two (Frischknecht and others,
  1983, USGS Open-File Report 83-702, eq. 1). This is the model a casing is fitted with when it has been measured on
  the ground; a positive strength is a casing magnetised downwards. `offset` gives the anomaly along a survey line
  that passes to the side of the well instead of over it. Several pole pairs are added by calling it once for each.
  It is a function of the `magnetics` module; `evaluate()` and `depth_limit()` do not use it and no result of theirs
  changes.
- One more row in the validation table: the pole pair against a thin vertical cylinder magnetised along its axis,
  computed from the cylinder's gradient tensor (two codes that share nothing; they agree to 2e-4 %).
- Tests that the function reproduces the airborne profiles calculated in the same report for two wells near Denver
  (its Figures 96, 97 and 101) from the pole pairs in its Table 2. That compares two implementations of one model;
  it is not a comparison with a measurement.

### Fixed
- The validation table in the README had not been regenerated since 0.7.0: the three rows added then (remanent
  sphere, vertical cylinder with remanence, Harmonica with remanence) were missing from it. The tests and the website
  were not affected; only the README's copy of the table.

## [0.7.1] - 2026-11-14

DOI [10.5281/zenodo.24210154](https://doi.org/10.5281/zenodo.24210154)

### Changed
- GPR results say plainly that the ground's properties do not change with frequency in the model, so no relaxation
  or scattering loss is included anywhere in the band, not only above 500 MHz; and they state the attenuation of
  their own host at 25 MHz and at 1 GHz (two new entries in `details`: `attenuation_db_per_m_25mhz` and
  `attenuation_db_per_m_1ghz`). In a low-loss host the two are the same (limestone:
  0.667 and 0.668 dB/m); in a conductive one the conduction loss rises with frequency (clay: 13.2 and 15.5 dB/m).
  The antenna changes the modelled depth limit only through the target-size factor: hardly for a target large against
  the wavelength, and in favour of the higher frequency for a small one, where the model's figures are most
  optimistic, because real ground loses more at high frequency. No number in a result changes; only the assumptions
  and the two new `details` entries.

## [0.7.0] - 2026-11-14

DOI [10.5281/zenodo.24209921](https://doi.org/10.5281/zenodo.24209921)

### Added
- Remanent magnetisation of the target in `evaluate()` and `depth_limit()`, for the `magnetic` and `gradient`
  methods. **The default is unchanged: with nothing given, the magnetisation is induced only and every earlier result
  stays as it was.** Two ways to give it, as target fields:
  - a vector: `remanence` (A/m), `remanence_inclination` and `remanence_declination` (degrees), all three together,
    added to the induced magnetisation;
  - a Koenigsberger ratio: `koenigsberger_ratio` (Q, remanent over induced). Q is applied to the magnetisation induced
    by the susceptibility contrast and taken along the present field, so the total is (1 + Q) times the induced one.
    That is the textbook ratio where the host's magnetisation is negligible (steel in soil), not in a magnetic host
    rock, and the direction is the optimistic case: a remanence pointing otherwise gives less, and against the field
    it partly cancels the induced part (give it as a vector for another direction).
  No material in the tables has a remanence or a Q of its own, and remanence of the host is not modelled. Every
  result's assumptions say which case it is, and the reproduction script carries the values that were used.
- Validation rows for remanence: a sphere with induced and remanent magnetisation in different directions against an
  independent code (Harmonica `dipole_magnetic`, 4e-14 %); a remanence at right angles to the field against the
  closed-form dipole field; and a vertical remanence against the vertical derivative of the gravity cylinder
  (Poisson's relation: a cross-check with this library's own gravity code, not an independent one).

### Changed
- The vacuum permeability in `detectability.magnetics` is the CODATA 2018 value (1.25663706212e-6 H/m), as in
  `detectability.gpr`, instead of 4π × 10⁻⁷. The two differ by 5.4e-10. Induced anomalies do not depend on it; a
  remanent magnetisation given in A/m does, and the comparison with Harmonica showed it (9e-8 % before, 4e-14 % after).
- The ERT service is sent only the target fields ERT uses, and only those that were given.

## [0.6.1] - 2026-11-14

DOI [10.5281/zenodo.24209492](https://doi.org/10.5281/zenodo.24209492)

### Added
- GPR: the reproduction script now writes the antenna frequency that was used when it was chosen from the target
  depth (`gpr_frequency`), so the script no longer depends on the depth-frequency rule staying the same; the result's
  `details` say where the frequency came from (`frequency_source`: `"auto"` or `"given"`).
- Water under either name: `fresh water` and `distilled water` resolve to the `water` row for density and
  susceptibility, and `water` resolves to `fresh water` for GPR, instead of the method coming back as not assessed.

### Changed
- Inputs that no survey can have are refused with a `ValueError` that names the field, instead of giving a number or
  an error from inside a model: a negative field or instrument noise (it used to disappear in the quadrature sum), a
  negative sensor height, a main field given with an inclination outside ±90°, a relative permittivity below 1, a
  negative conductivity, a resistivity of zero or less, a date that is not an ISO date, a value of the wrong type
  (text where a number belongs, a boolean, NaN or infinity), `methods` that is not a list of names, and a target or
  survey that is not a dictionary. A gravity, magnetic or gradient assessment with zero effective noise is refused as
  well: it used to return an infinite signal-to-noise ratio.
- The magnetic assumption line no longer says "no remanence unless given": `evaluate()` takes no remanence. It now
  says that the result is for induced magnetisation only. (The model functions in `detectability.magnetics` still
  accept a remanent magnetisation.)

## [0.6.0] - 2026-11-13

DOI [10.5281/zenodo.24200875](https://doi.org/10.5281/zenodo.24200875)

### Added
- `depth_limit()`: the inverse of a detectability assessment. Instead of "can this method see the target at this
  depth?", it answers "how deep can the target be before the method loses it?" — the question a survey plan turns on.
  New module `detectability.limits`, exported as `depth_limit` and `Limit`.
  `depth_top` on the target is ignored and may be left out; where the shape needs a `depth_bottom`, the body keeps its
  thickness as it moves down. `threshold` defaults to the clearly-detectable signal-to-noise and takes
  `detect.MARGINAL` for the lower one; `search`, `steps` and `refine` control the sweep.
  A coarse geometric scan brackets the **shallowest** crossing of the threshold and a bisection refines it, so a
  response that steps rather than falls smoothly with depth — as GPR does when the antenna frequency is left to the
  default and chosen from the depth — still gives the conservative answer. The result says when a method never
  reaches the threshold at all, and reports the signal-to-noise at the shallowest depth searched for context.

## [0.5.0] - 2026-11-11

DOI [10.5281/zenodo.24136298](https://doi.org/10.5281/zenodo.24136298)

### Added
- Electrical resistivity tomography: a new method, `ert`, and module `detectability.ert` (optional dependency pyGIMLi,
  `pip install "detectability[ert]"`). Electrodes centred over the target (survey fields `ert_array`: dipole-dipole,
  Wenner, Schlumberger or gradient; `ert_electrodes`, default 48; `ert_spacing`, default a spread about six times the
  depth to reach; `ert_noise`, default 3 %). The apparent resistivities with and without the target, on the same
  finite-element mesh, give the data anomaly and S/N; with `ert_invert` (default on) noisy synthetic data are inverted
  and the result says whether the target is recovered (a detectable verdict is lowered to marginal if not). Typical
  resistivities from Loke (1999, Table 1, after Keller & Frischknecht 1966); target fields `resistivity` and
  `host_resistivity` override them. Without pyGIMLi the method is reported as not available, or computed by an ERT
  service if `DETECTABILITY_ERT_URL` is set.
- Validation rows: pyGIMLi's apparent resistivity over homogeneous ground, and a two-layer Wenner sounding against the
  image-series solution; the values are stored (`data/ert_reference.json`, `tools/ert_reference.py --check`) and CI
  recomputes them in a separate job with pyGIMLi.

### Fixed
- The reproduction script wrote booleans as JSON (`true`); it now writes Python (`True`) and leaves out the settings of
  methods that were not asked for.

## [0.4.0] - 2026-11-11

DOI [10.5281/zenodo.24134972](https://doi.org/10.5281/zenodo.24134972)

### Added
- Ground-penetrating radar: a new method, `gpr`, and module `detectability.gpr`. The echo of the target's top surface
  (reflection coefficient, two-way attenuation, spreading and a target-size factor) is compared with the system
  performance (survey field `gpr_system_performance`, default 100 dB). Antenna centre frequency `gpr_frequency` (MHz;
  default from the target depth), velocity and attenuation from the exact complex wavenumber, trace spacing at most a
  quarter wavelength, recording window. Typical relative permittivity and conductivity of fourteen materials (Davis &
  Annan 1989), new materials such as `dry sand`, `wet sand`, `silt`, `ice` and `metal` (perfect conductor); target
  fields `permittivity`, `conductivity`, `host_permittivity` and `host_conductivity` override the table. A vertical
  contact is not assessed by GPR.
- Validation rows: low-loss attenuation limit, lossless velocity, reflection coefficient, very large sphere against a
  flat reflector, and the velocities of ten materials against Davis & Annan's table.
- `MethodResult.details`: method-specific figures (for GPR: frequency, velocity, attenuation, reflection coefficient,
  two-way time, time window, vertical resolution, margin).

## [0.3.0] - 2026-11-04

DOI [10.5281/zenodo.23949047](https://doi.org/10.5281/zenodo.23949047)

### Added
- Magnetic vertical gradient: a new method, `gradient`, models the reading of a two-sensor vertical gradiometer, the
  total-field anomaly at the lower sensor minus that at the upper sensor, in nT over the baseline. Instrument presets
  from the manufacturers' data sheets: Bartington Grad601 (1 m baseline, 0.1 nT), Sensys FGM650 (0.65 m, 0.04 nT),
  Foerster FEREX 4.034 (0.55 m, 0.04 nT) and GEM GSM-19G (0.56 m, 0.031 nT). Survey fields `gradiometer`,
  `gradient_field_noise` (default 0.5 nT, an assumption), `gradient_instrument_noise`, `gradiometer_height` (default
  0.2 m) and `gradiometer_baseline`.
- Validation row: the gradiometer reading of a sphere at the pole against the closed-form dipole field at both sensors.
- `DEFAULT_METHODS`: the default methods stay `gravity` and `magnetic`; `gradient` is added on request.

## [0.2.1] - 2026-11-04

DOI [10.5281/zenodo.23948416](https://doi.org/10.5281/zenodo.23948416)

### Added
- Published on PyPI: `pip install detectability`. Releases are uploaded from GitHub Actions with trusted publishing
  (no stored token); the package is built, checked with `twine check --strict` and tested before upload.
- Package metadata: supported Python versions, and links to the documentation, validation, issue tracker and citation.

### Changed
- The reproduction script from `Report.script()` pins the exact version (`pip install "detectability==0.2.1"`).
- Absolute links in the README, so they also work on PyPI.

No change to the models or results.

## [0.2.0] - 2026-11-04

DOI [10.5281/zenodo.23947287](https://doi.org/10.5281/zenodo.23947287)

### Added
- `gravity.vertical_cylinder_tensor`: the gravity gradient tensor of a vertical cylinder.
- Validation against an independent code: six "Independent code" rows compare the prism, the sphere and the vertical
  dyke (gravity and magnetic) with Harmonica 0.7.0 (Fatiando a Terra Project,
  [doi:10.5281/zenodo.13308312](https://doi.org/10.5281/zenodo.13308312)). The reference values are stored in
  `data/harmonica_reference.json`; `tools/harmonica_reference.py --check` recomputes them, and a CI job does so on
  every change. Harmonica is an optional extra (`pip install -e ".[validation]"`), not a dependency.
- Four validation rows for the vertical cylinder: exact on-axis formula, cross-section quadrature, volume dipole
  quadrature (magnetic) and Poisson's relation.

### Changed
- **The vertical cylinder is now exact** in gravity and magnetics. The volume integral is done in closed form in depth
  and along each ray from the station, leaving one integral round the rim, summed with the trapezoid rule to about 15
  digits, also right above the rim. It replaces a square prism of equal cross-section, which was off by 0.34 % in
  gravity and 0.67 % in the magnetic field on the axis of the validation example: **vertical-cylinder results change
  by up to that amount.** The validation tolerance went from 3 % to 1e-10 %.

## [0.1.1] - 2026-11-03

DOI [10.5281/zenodo.23932438](https://doi.org/10.5281/zenodo.23932438)

### Changed
- Instrument presets checked against the manufacturers' data sheets; each preset records its figure and source
  (`detect.INSTRUMENTS`), and every result states it. LaCoste & Romberg G 10 → 20 µGal (upper value of the stated
  repeatability), proton precession 0.2 → 0.1 nT (Geometrics G-856AX), Overhauser 0.05 → 0.022 nT (GEM GSM-19 v7),
  caesium vapour 0.01 → 0.008 nT (Geometrics G-858). Magnetic verdicts are practically unchanged, because field noise
  dominates.

### Removed
- The fluxgate gradiometer preset: a gradiometer measures a vertical gradient, not the total-field anomaly modelled.

## [0.1.0] - 2026-11-03

DOI [10.5281/zenodo.23931816](https://doi.org/10.5281/zenodo.23931816)

### Added
- First public release. `evaluate()` models the gravity and magnetic anomaly of a described target along a profile,
  takes the main field from IGRF-14 for the location and date, compares the anomaly with instrument and field noise,
  and returns a verdict per method, the recommended method, station spacing, profile length, every assumption and a
  script that reproduces the result.
- Gravity: sphere, horizontal cylinder, rectangular prism (Nagy; Plouff) and its gradient tensor, vertical cylinder,
  vertical step, dyke of any dip, 2D polygon (Talwani; Won & Bevis). Magnetics (induced and remanent magnetisation):
  sphere, horizontal cylinder, prism, vertical cylinder, 2D polygon, dyke of any dip, vertical contact.
- Validation module and tests against independent results; CI on Python 3.10–3.13.

[0.5.0]: https://github.com/mukremin-nergiz/detectability/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/mukremin-nergiz/detectability/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/mukremin-nergiz/detectability/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/mukremin-nergiz/detectability/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/mukremin-nergiz/detectability/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/mukremin-nergiz/detectability/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/mukremin-nergiz/detectability/releases/tag/v0.1.0
