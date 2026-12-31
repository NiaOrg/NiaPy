# Changelog

<!-- insertion marker -->
## [2.8.1](https://github.com/NiaOrg/NiaPy/releases/tag/v2.8.1) - 2026-12-31

[Compare with v2.8.0](https://github.com/NiaOrg/NiaPy/compare/v2.8.0...v2.8.1)

### Fixed

- fix(repair): reflect coordinates by their distance past each bound ([d32139d](https://github.com/NiaOrg/NiaPy/commit/d32139d52c53910611e0692142659f4d159e486d) by loaff123).
- Fix the acceptance probability of worse solutions in SimulatedAnnealing ([a8f9754](https://github.com/NiaOrg/NiaPy/commit/a8f97543f3b2b845505d99b590d02ecb68e6d538) by Egbertjing).
- Fix the moves of GlowwormSwarmOptimization ([8cbebf3](https://github.com/NiaOrg/NiaPy/commit/8cbebf348456f24c66676c690a187de40e856680) by juno-kyojin).
- Fix the butterfly adjusting operator and elitism of MonarchButterflyOptimization ([072f796](https://github.com/NiaOrg/NiaPy/commit/072f7965ce9dc52be4a17acb31e7a2288363fbaa) by juno-kyojin).
- Fix ModifiedSchwefel and ExpandedGriewankPlusRosenbrock ([d697b71](https://github.com/NiaOrg/NiaPy/commit/d697b7161dd7e72d0777e58e0378bb05b5cbb1d4) by juno-kyojin).
- Fix the reflection condition in NelderMeadMethod ([6c3eef6](https://github.com/NiaOrg/NiaPy/commit/6c3eef609d1cc1e8bcd7c5f21f4b9c4614f98c89) by Maidul Hasan Masum).
- Fix r1 in SineCosineAlgorithm always being zero ([c816da7](https://github.com/NiaOrg/NiaPy/commit/c816da7de20ab4c931a18082db6eaeaa80b7eed8) by Egbertjing).
- Fix the formulas of seven benchmark problems ([4430cde](https://github.com/NiaOrg/NiaPy/commit/4430cde428c43e571c0b5d77110f1121c4e761d0) by levii831).
- Use selection and crossover in GeneticAlgorithm ([ffdf2ee](https://github.com/NiaOrg/NiaPy/commit/ffdf2ee5d5836b95d5755b769733e2351ad383c7) by Egbertjing).
- Keep the objective sign when plotting maximization by evaluation ([cdb3527](https://github.com/NiaOrg/NiaPy/commit/cdb3527bf5f36412e88e1d3bb4650245287a5f54) by SleepyBeethoven).
- Decay r1 in SineCosineAlgorithm when only max_evals is set ([9480d2e](https://github.com/NiaOrg/NiaPy/commit/9480d2ebdeb1c6969d6080daa327ca2656abc6f1) by Egbertjing).

## [2.8.0](https://github.com/NiaOrg/NiaPy/releases/tag/2.8.0) - 2026-12-17

<small>[Compare with v2.7.1](https://github.com/NiaOrg/NiaPy/compare/v2.7.1...2.8.0)</small>

### Added

- Add Multi-population based Differential Evolution (MDE) algorithm ([0971698](https://github.com/NiaOrg/NiaPy/commit/09716989148f00affd211c43579ea722ef4a0a29) by aekarkinli). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Fixed

- fix(runner,factory,cli): isolate per-run state, surface failures, and clarify errors (#774) ([b7b9931](https://github.com/NiaOrg/NiaPy/commit/b7b9931b3f1d9aeaa4a53111d0e25fd7ab18f5b4) by Grega Vrbančič). Co-authored-by: Copilot Autofix powered by AI <175728472+Copilot@users.noreply.github.com>

## [v2.7.1](https://github.com/NiaOrg/NiaPy/releases/tag/v2.7.1) - 2026-08-17

<small>[Compare with v2.7.0](https://github.com/NiaOrg/NiaPy/compare/v2.7.0...v2.7.1)</small>

### Added

- Add Anarchic Society Optimization (ASO) algorithm ([3cf20a5](https://github.com/NiaOrg/NiaPy/commit/3cf20a57954178a2b9c5cf057aa572ae94f7abef) by zhukovamaria).

### Fixed

- Fix D212/D211/D213 per latest Codacy report ([ebc6aed](https://github.com/NiaOrg/NiaPy/commit/ebc6aed86438db2d4de213812da4e066e524b4a7) by zhukovamaria).
- Fix D203, D212, D200 docstring issues ([cba5903](https://github.com/NiaOrg/NiaPy/commit/cba59037d82654aa00f2a073873df90596482d3f) by zhukovamaria).
- Fix docstring style consistently (D212/D213/D406/D407) ([313a42d](https://github.com/NiaOrg/NiaPy/commit/313a42df09601f065031296fce140a1678c08e6c) by zhukovamaria).
- Fix last D212 docstring issue ([8f6694b](https://github.com/NiaOrg/NiaPy/commit/8f6694b15a07058e08b9ecb455188035b91e4a56) by zhukovamaria).
- Fix Codacy docstring style issues (D213, D406, D407, D413) ([b9558e3](https://github.com/NiaOrg/NiaPy/commit/b9558e35ddab1452805d30259b590033d8fc62bd) by zhukovamaria).
- Fix variadics in set_parameters and init ([d54e841](https://github.com/NiaOrg/NiaPy/commit/d54e84116534c26253b2473a1e8c535e11a81535) by zhukovamaria).
- Fix Codacy errors: matching run_iteration/set_parameters signatures ([9bc7947](https://github.com/NiaOrg/NiaPy/commit/9bc794709d76521633260ed85f4f10c04c6eff7e) by zhukovamaria).

### Removed

- Remove scipy dependency, implement euclidean with numpy ([ae50a6c](https://github.com/NiaOrg/NiaPy/commit/ae50a6ca4ffbbb1707a60d58435bdd90bfac06a0) by zhukovamaria).

## [v2.7.0](https://github.com/NiaOrg/NiaPy/releases/tag/v2.7.0) - 2026-02-06

<small>[Compare with v2.6.1](https://github.com/NiaOrg/NiaPy/compare/v2.6.1...v2.7.0)</small>

### Added

- Add tests, example, and algorithm documentation for MShOA ([d5968ef](https://github.com/NiaOrg/NiaPy/commit/d5968ef239a6b556c8c15a0bc67deb8fa098af1e) by gunbaz).

### Fixed

- Fix Codacy style issues for MShOA ([812e420](https://github.com/NiaOrg/NiaPy/commit/812e420b1bd242022769fe23465cc477e2be099a) by gunbaz).

### Removed

- Remove executable perms from examples/run_all.sh ([ae83472](https://github.com/NiaOrg/NiaPy/commit/ae83472e07db5af7d15c0873c9b8bc4fb7423ca8) by Benjamin A. Beasley).
- Remove trailing whitespace in MShOA ([08a7e84](https://github.com/NiaOrg/NiaPy/commit/08a7e846a132877934f11e9c4b4f556fe746d0f0) by gunbaz).
- Remove blank line in test_run_iteration ([d21cdbe](https://github.com/NiaOrg/NiaPy/commit/d21cdbe5c508f4013a82ed55426aa9b58c069f85) by gunbaz).

## [v2.6.1](https://github.com/NiaOrg/NiaPy/releases/tag/v2.6.1) - 2025-11-24

<small>[Compare with v2.6.0](https://github.com/NiaOrg/NiaPy/compare/v2.6.0...v2.6.1)</small>

## [v2.6.0](https://github.com/NiaOrg/NiaPy/releases/tag/v2.6.0) - 2025-11-21

<small>[Compare with v2.5.2](https://github.com/NiaOrg/NiaPy/compare/v2.5.2...v2.6.0)</small>

### Fixed

- fix: dependecies and conda build (#720) ([2f86304](https://github.com/NiaOrg/NiaPy/commit/2f86304188d1ce8b4f511f65949711a82ab2bf97) by Grega Vrbančič). Co-authored-by: Copilot <175728472+Copilot@users.noreply.github.com>, Co-authored-by: Copilot <198982749+Copilot@users.noreply.github.com>, Co-authored-by: GregaVrbancic <1894788+GregaVrbancic@users.noreply.github.com>

## [v2.5.2](https://github.com/NiaOrg/NiaPy/releases/tag/v2.5.2) - 2025-01-06

<small>[Compare with v2.5.1](https://github.com/NiaOrg/NiaPy/compare/v2.5.1...v2.5.2)</small>

### Fixed

- Fix ([54ef8df](https://github.com/NiaOrg/NiaPy/commit/54ef8df9166e8df9518ec4f0a3faca09a7d4ee86) by Grega Vrbančič).
- fix dependabot config ([109563f](https://github.com/NiaOrg/NiaPy/commit/109563f3b51ba16ff809ae9cffc2f7f2e8c1ded3) by Grega Vrbančič).
- Fix numpy 2.0 compatibility in ILSHADE implementation ([99cb246](https://github.com/NiaOrg/NiaPy/commit/99cb246ed483d5961d4ff17395732abcb85dced1) by Iztok Fister Jr.).

## [v2.5.1](https://github.com/NiaOrg/NiaPy/releases/tag/v2.5.1) - 2024-10-29

<small>[Compare with v2.3.1](https://github.com/NiaOrg/NiaPy/compare/v2.3.1...v2.5.1)</small>

### Added

- added run and test files ([362f5a9](https://github.com/NiaOrg/NiaPy/commit/362f5a933a149f76c1f9c421c44938f97c162e54) by Grega).

### Fixed

- fix: scout bee phrase of ABC ([81a4fd9](https://github.com/NiaOrg/NiaPy/commit/81a4fd92ea3834a0224835639aaf706eeb2340e0) by 陈薛强).
- fixed comma __init__.py ([2c6e4f2](https://github.com/NiaOrg/NiaPy/commit/2c6e4f29ef686102fedea8e4cc5e7039b2d0ced6) by GregaRubin).
- fixed numpy compatibility errors ([6ba82fa](https://github.com/NiaOrg/NiaPy/commit/6ba82fa28fb68644b2cee16976fd69d834709001) by zStupan).

## [v2.3.1](https://github.com/NiaOrg/NiaPy/releases/tag/v2.3.1) - 2024-05-17

<small>[Compare with v2.3.0](https://github.com/NiaOrg/NiaPy/compare/v2.3.0...v2.3.1)</small>

### Fixed

- fix: workflow for publishing to pypi ([9e61439](https://github.com/NiaOrg/NiaPy/commit/9e61439fb080b72deec22e8e96c7bd20772b981a) by Grega Vrbančič).

## [v2.3.0](https://github.com/NiaOrg/NiaPy/releases/tag/v2.3.0) - 2024-05-17

<small>[Compare with v2.2.0](https://github.com/NiaOrg/NiaPy/compare/v2.2.0...v2.3.0)</small>

## [v2.2.0](https://github.com/NiaOrg/NiaPy/releases/tag/v2.2.0) - 2024-05-17

<small>[Compare with 2.1.0](https://github.com/NiaOrg/NiaPy/compare/2.1.0...v2.2.0)</small>

### Added

- add example code ([de3a522](https://github.com/NiaOrg/NiaPy/commit/de3a5229dfd366634ab0321e6421ba9817519450) by zStupan).

### Removed

- Remove TestingTask class ([d783f69](https://github.com/NiaOrg/NiaPy/commit/d783f69f6049c9baa6dc79189c47e1ac16d96a75) by zStupan).

## [2.1.0](https://github.com/NiaOrg/NiaPy/releases/tag/2.1.0) - 2023-12-19

<small>[Compare with 2.0.5](https://github.com/NiaOrg/NiaPy/compare/2.0.5...2.1.0)</small>

### Added

- Add repology badge ([6d56ff5](https://github.com/NiaOrg/NiaPy/commit/6d56ff579d42c5a4960f7ff5e7d482628bdb3967) by Iztok Fister Jr).
- Added pyproject.toml and poetry lock ([f459f56](https://github.com/NiaOrg/NiaPy/commit/f459f56152fa8da1e027d125233f44931706bff0) by zStupan).
- added before_run and after_run callbacks. added a reference to the algorithm in Callback class ([f54f7c2](https://github.com/NiaOrg/NiaPy/commit/f54f7c2008a20eee90ce1447406bfd7e3fa9dcab) by zStupan).
- added callback example ([ea82514](https://github.com/NiaOrg/NiaPy/commit/ea82514dff8aa252652c7f7dd7ad059d91721c92) by zStupan).
- Added callbacks, removed the run_task and iteration_generator methods, moved functionallity to Algorithm.run ([cc08dac](https://github.com/NiaOrg/NiaPy/commit/cc08dac1163f96bb6ee2ed394a333ebe730b2582) by zStupan).

### Fixed

- fixed tests ([a9e68b4](https://github.com/NiaOrg/NiaPy/commit/a9e68b4f9f3926aaa5ee586c0fc69a0fc597bf90) by zStupan).
- fix pypi workflow ([5966cf3](https://github.com/NiaOrg/NiaPy/commit/5966cf330a89ec282008d0395cab47e4261b7e89) by zStupan).
- fix docs warnings ([ab71ddc](https://github.com/NiaOrg/NiaPy/commit/ab71ddcd5b840fdc4032eeec44d37f9be8be91c0) by zStupan).

### Removed

- removed unused files ([a48d1ff](https://github.com/NiaOrg/NiaPy/commit/a48d1ffd342aea27dbb1f81780acca7ed8fddce5) by zStupan).
- remove pytest-custom-exit-code plugin ([90a15ed](https://github.com/NiaOrg/NiaPy/commit/90a15ed1b9cb85c399616370d9f76f182ef59f43) by zStupan).

## [2.0.5](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.5) - 2023-03-26

<small>[Compare with 2.0.4](https://github.com/NiaOrg/NiaPy/compare/2.0.4...2.0.5)</small>

### Fixed

- fixed exporting to excel ([45d0e5f](https://github.com/NiaOrg/NiaPy/commit/45d0e5ff3f0d327b21d35704af49b76370bc5da2) by zStupan).

## [2.0.4](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.4) - 2022-11-20

<small>[Compare with 2.0.3](https://github.com/NiaOrg/NiaPy/compare/2.0.3...2.0.4)</small>

### Fixed

- Fix lint errors ([51d46b2](https://github.com/NiaOrg/NiaPy/commit/51d46b22dbda926b8d69e8dbfedd8f3099db1d44) by zStupan).

## [2.0.3](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.3) - 2022-09-03

<small>[Compare with 2.0.2](https://github.com/NiaOrg/NiaPy/compare/2.0.2...2.0.3)</small>

### Fixed

- Fix issue with verions ([8c2db3e](https://github.com/NiaOrg/NiaPy/commit/8c2db3edac1b853facc90f1eaffc41e21b45a64d) by Grega Vrbančič).
- fixes in lshade.py ([25704ba](https://github.com/NiaOrg/NiaPy/commit/25704bae949238ef41ad93513c830554b45381bd) by Ales).
- fixes in  shade.py ([e6e5a4a](https://github.com/NiaOrg/NiaPy/commit/e6e5a4a37af903e081e7598718e4923b94886b0b) by Ales).

## [2.0.2](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.2) - 2022-05-22

<small>[Compare with 2.0.1](https://github.com/NiaOrg/NiaPy/compare/2.0.1...2.0.2)</small>

### Added

- Added get_parameters to ParticleSwarmOptimization ([9a392f6](https://github.com/NiaOrg/NiaPy/commit/9a392f60431ffa8069bc981257e1178627fbf315) by zStupan).

### Fixed

- Fix get_parameters ([c8acca8](https://github.com/NiaOrg/NiaPy/commit/c8acca835654449c08240416bb04cc075f883a28) by zStupan).

## [2.0.1](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.1) - 2022-03-05

<small>[Compare with 2.0.0](https://github.com/NiaOrg/NiaPy/compare/2.0.0...2.0.1)</small>

### Added

- Add instructions for install from AUR ([e437349](https://github.com/NiaOrg/NiaPy/commit/e43734905f8c60356b5e824f9f2ae0eec15a73c6) by Carlos Aznarán Laos).
- Add nice badge for showing the total downloads of this package (#370) ([08f24ff](https://github.com/NiaOrg/NiaPy/commit/08f24ffc79fe324bc9c66ee7186ef98633026005) by firefly-cpp). Co-authored-by: Grega Vrbančič <grega.vrbancic@gmail.com>
- Add incremental testing to main workflow supported with cache (#369) ([652f482](https://github.com/NiaOrg/NiaPy/commit/652f482c1212d60ffa156eeadd712a5a7b20b9c9) by Grega Vrbančič).
- Add pytest-testmon to reduce the execution time of tests. (#366) ([906db6c](https://github.com/NiaOrg/NiaPy/commit/906db6cbd082ebb3b4ac8f96e969914fba1860da) by Grega Vrbančič).

### Fixed

- fix formatting ([5b2c174](https://github.com/NiaOrg/NiaPy/commit/5b2c174c5d8c085191be1cea4dbbac1547cc4f90) by zStupan).
- Fix example ([9f0d807](https://github.com/NiaOrg/NiaPy/commit/9f0d8070946d3799cb94343b7d7821536ba27aea) by zStupan).
- fix broken flake8 ([6433e0e](https://github.com/NiaOrg/NiaPy/commit/6433e0e00857c530cdccc1d3e6c99e5b4b47a360) by zStupan).
- Fix setup error ([6f26a93](https://github.com/NiaOrg/NiaPy/commit/6f26a93703162726a949db5e2997e7c5a2ad0b59) by zStupan).
- Fix bash configuration in main workflow ([4f9108c](https://github.com/NiaOrg/NiaPy/commit/4f9108cebca729a8dd6d60c9569be29ea0846b14) by Grega Vrbančič).
- fixed linter error ([fe545db](https://github.com/NiaOrg/NiaPy/commit/fe545db33a31465bdefd0f3103cca2ef5c43f645) by zStupan).
- fixed Alpine2 test ([1bc80de](https://github.com/NiaOrg/NiaPy/commit/1bc80de124d7503d81f67c46ab55f54947a818c8) by zStupan).
- Fixed clonalg implementation ([d14257c](https://github.com/NiaOrg/NiaPy/commit/d14257ccb7868c7519ae72f8886d2e1722cc95e8) by zStupan).
- Fixed michalewicz references ([4e1324e](https://github.com/NiaOrg/NiaPy/commit/4e1324ed9988aa27999f5d8a86a29cb581a01981) by Francisco J. Solis).
- Fixed more typos in Python files ([5b38deb](https://github.com/NiaOrg/NiaPy/commit/5b38debe1f81788082153af59d2ce3a7c314eae4) by Francisco J. Solis).
- Fixed typos over comments on Python files ([3698516](https://github.com/NiaOrg/NiaPy/commit/3698516f1c46fc0e64e535ef5e87fce2f17e1351) by Francisco J. Solis).

## [2.0.0](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0) - 2021-12-27

<small>[Compare with 1.0.1](https://github.com/NiaOrg/NiaPy/compare/1.0.1...2.0.0)</small>

### Added

- Add badge for Fedora (#356) ([c707ed3](https://github.com/NiaOrg/NiaPy/commit/c707ed30a1f4011fd3e4d68f4e904022a8530d03) by firefly-cpp).
- Add test_loa.py ([393b495](https://github.com/NiaOrg/NiaPy/commit/393b49596aaca6ee56f179f31d82557feff45064) by AljoM).
- Added an algorithm ([8a323c0](https://github.com/NiaOrg/NiaPy/commit/8a323c0255ff302d599a8ff80833bfd15c80a985) by AljoM).
- Added run_loa.py ([8788848](https://github.com/NiaOrg/NiaPy/commit/8788848cea21e5bf0b84007fc993f812405d9a56) by AljoM).
- Added loa.py ([2d7f1d4](https://github.com/NiaOrg/NiaPy/commit/2d7f1d4d8dd15c778b3a7a2c02be3851a6c7d892) by AljoM).
- Added missing test problems. ([e7323ce](https://github.com/NiaOrg/NiaPy/commit/e7323ce952d3a67059014f4e78796016c43ed0c9) by zStupan).
- Added CLONALG. ([95df86c](https://github.com/NiaOrg/NiaPy/commit/95df86c51d37dbb9401cfa420bdf6800d42b34e8) by zStupan).
- Add Python 3.10 tag (#336) ([ae8e112](https://github.com/NiaOrg/NiaPy/commit/ae8e1128bfe07034d6cf6f2c930a9f6e7d2443bc) by firefly-cpp).
- added Problems.md ([bf7a5df](https://github.com/NiaOrg/NiaPy/commit/bf7a5df3f5727c4eaaa95c68bf7161953ef7a229) by zStupan).
- added feature selection tutorial ([57965bf](https://github.com/NiaOrg/NiaPy/commit/57965bfcf6143fa28b09ff73e7613a1ab079995a) by zStupan).
- added missing algorithms to factory ([9306a5c](https://github.com/NiaOrg/NiaPy/commit/9306a5c456ee9006780cdae3be95b32a342b8ed8) by zStupan).
- Added flag to enable/disable swarming ([a6bdd5e](https://github.com/NiaOrg/NiaPy/commit/a6bdd5e4f3d2a7deec6042aff92dd2685f05f264) by zStupan).
- Added factory util functions. ([0a401cc](https://github.com/NiaOrg/NiaPy/commit/0a401ccb25bda64b09a398a969da66f15aaea6d5) by zStupan).
- added a more robust backwards compatible check for main thread ([4bcd79f](https://github.com/NiaOrg/NiaPy/commit/4bcd79f14edfe1eb4adc9bd3f7ed5b89554e62bf) by zStupan).
- Added BFOA example ([fed0b20](https://github.com/NiaOrg/NiaPy/commit/fed0b204a2244af86732ec18e56257ce40aea095) by zStupan).
- Added BFOA implementation ([0b5b6a8](https://github.com/NiaOrg/NiaPy/commit/0b5b6a8c18b711284d47668f5c5311213811eb02) by zStupan).
- Added mean skipping NaNs and infs ([ca02a4d](https://github.com/NiaOrg/NiaPy/commit/ca02a4dd70ae99d027695ba1069c133a95297c0b) by Francisco J. Solis-Munoz).
- Add workflow for publish to anaconda, setup.py fixes (#259) ([16532a5](https://github.com/NiaOrg/NiaPy/commit/16532a5ef66356b043ac8731e5d666e8aaf43f76) by Grega Vrbančič).
- Add python 3.8 (#250) ([1526826](https://github.com/NiaOrg/NiaPy/commit/15268263e2709a71df970c9529a3eeb2d6a78498) by Grega Vrbančič).
- Added fixes for BA algorithms. ([26e8367](https://github.com/NiaOrg/NiaPy/commit/26e83675a2ec4ee36472fe5221886787348bfe96) by Klemen@Haxor).
- Added fixes for flake ([336aafe](https://github.com/NiaOrg/NiaPy/commit/336aafe6aedc562a8a513b60d7c0e99123ef3b0e) by Klemen@Haxor).
- Added some fixes to the examples ([3998385](https://github.com/NiaOrg/NiaPy/commit/399838510dca1f4a13d5d16e224a9cb7c01afb95) by Klemen@Haxor).
- Added some fixes for BA algorithms ([556c136](https://github.com/NiaOrg/NiaPy/commit/556c136d896b04095552147d890bc307d0bb4964) by Klemen@Haxor).
- Added fixed exampels ([7e9cafd](https://github.com/NiaOrg/NiaPy/commit/7e9cafdf32ce59bdb9045f6ca8c751be695eff5c) by Klemen Berkovic).
- Added some fixes for non ASCII ([9374895](https://github.com/NiaOrg/NiaPy/commit/9374895ba562a157550382c8da7a7d5171ec2dad) by Klemen@Haxor).
- Added new algorithms and test for them ([505d250](https://github.com/NiaOrg/NiaPy/commit/505d250376e16397a5278ea271db0d88bccefd2c) by Klemen@Haxor).
- Added some igneing for flake ([1eafb9f](https://github.com/NiaOrg/NiaPy/commit/1eafb9fc1a37d1edff00282bf5290b3cd0fffb05) by Klemen@Haxor).
- Added fixes for ploting method of convegence graph ([20460fe](https://github.com/NiaOrg/NiaPy/commit/20460fecb8d585dad388a1c63a1cf58c7c269b5d) by Klemen@Haxor).
- Added new tests for tasks and added fix for conv plot ([e92dd26](https://github.com/NiaOrg/NiaPy/commit/e92dd266466ab98666bed62cb1f1b41b40d0df85) by Klemen@Haxor).
- Added new fixes for tests. ([d6c518f](https://github.com/NiaOrg/NiaPy/commit/d6c518f49271bad73958c78d00677500de08267a) by Klemen@Haxor).
- Added fixes for tests ([3c8bb50](https://github.com/NiaOrg/NiaPy/commit/3c8bb50f76320bdde9659d328149e06fb665ab41) by Klemen@Haxor).
- Added some fixes for flake ([ef0a038](https://github.com/NiaOrg/NiaPy/commit/ef0a038b1851bbee7f86e459151079a4e616e0a8) by Klemen@Haxor).
- Added fixed runing problems based on docstrings ([cd6a10b](https://github.com/NiaOrg/NiaPy/commit/cd6a10b16bbe5eb3fd2b83728c1cfc08ca170472) by Klemen@Haxor).
- Added new fixes for tests ([2d52403](https://github.com/NiaOrg/NiaPy/commit/2d52403b81b3f108c591d2557a6a10d386c36b0a) by Klemen@Haxor).
- Added updated examples ([a9e46f9](https://github.com/NiaOrg/NiaPy/commit/a9e46f99dd4ce787da01deccba534701e8450458) by Klemen@Haxor).
- Added missing examples for the algorithms ([26af264](https://github.com/NiaOrg/NiaPy/commit/26af2643303455646f773c6c239dc5566f22394c) by Klemen@Haxor).
- Added fixes for SCA algorithm for new interface ([90f6f09](https://github.com/NiaOrg/NiaPy/commit/90f6f09959c25fc0ea3ad5ac1428f2b2d813d233) by Klemen@Haxor).
- Added fixes for MKE algorithm for new interface ([0e6423b](https://github.com/NiaOrg/NiaPy/commit/0e6423b5b3ecb737679ce268774332ad5f15c361) by Klemen@Haxor).
- Added fixes for MFO algorihm for new interface ([22f9a0a](https://github.com/NiaOrg/NiaPy/commit/22f9a0a5a975c1ccd4d1bc6c2ed2a0d4eee0a6ae) by Klemen@Haxor).
- Added fixes for MBO algoirhm for new interface ([56c18b2](https://github.com/NiaOrg/NiaPy/commit/56c18b2f4c99fd3e4368f898ff89390ba5aa6451) by Klemen@Haxor).
- Added fixes for KH algorithm for the new interface ([6003347](https://github.com/NiaOrg/NiaPy/commit/600334789838c741196e9b796a1dcf8ef632fd47) by Klemen@Haxor).
- Added fixes for HS algorithm for new interface ([9a17f44](https://github.com/NiaOrg/NiaPy/commit/9a17f447e0d39e6939a6cde42fbd075ab4f08c8c) by Klemen@Haxor).
- Added fixes for GWO algorithm for new interface ([d3e20e8](https://github.com/NiaOrg/NiaPy/commit/d3e20e8d738e3c40931e146bd6554c1f661ee950) by Klemen@Haxor).
- Added fixes for GSO algorithm for new interface ([4c22207](https://github.com/NiaOrg/NiaPy/commit/4c22207b1cdec0758db14ed6eb8939a89ee5dfb4) by Klemen@Haxor).
- Added fixes for GSA algorithm for new interface ([e14408b](https://github.com/NiaOrg/NiaPy/commit/e14408bdd5080f4fbd09a115038f0247ddd681ee) by Klemen@Haxor).
- Added fixes for GA algorithm for new interface ([6fc51bc](https://github.com/NiaOrg/NiaPy/commit/6fc51bcd84bf4db3b6102bf5578e88b71620260f) by Klemen@Haxor).
- Added fixes for FWA algorihtm for new interface ([de680bb](https://github.com/NiaOrg/NiaPy/commit/de680bb7a29f569703d3d938cda5856213546c21) by Klemen@Haxor).
- Added fixes for FSS algorithm for the new interface ([8310e9e](https://github.com/NiaOrg/NiaPy/commit/8310e9ed926c78f1f4e83f6011de49fcc767ad3f) by Klemen@Haxor).
- Added fixes for FPA algorithm for the new interface ([0cb319b](https://github.com/NiaOrg/NiaPy/commit/0cb319bd7f6bb296c9599d9372c6a84edf6bf6aa) by Klemen@Haxor).
- Added fixes for FOA algorithm for the new interface ([7fb43b1](https://github.com/NiaOrg/NiaPy/commit/7fb43b1abaf942d90783bd652e3d7c44babd4c8c) by Klemen@Haxor).
- Added fixes for FA algorithm for the new interface ([b8c79aa](https://github.com/NiaOrg/NiaPy/commit/b8c79aa671931b3d9235f31de28670b9eaa0a553) by Klemen@Haxor).
- Added fixes for ES algorithms for the new interface ([fbb51ac](https://github.com/NiaOrg/NiaPy/commit/fbb51acd2b3deaa8e0c40499b5d6c5e8a44ddba1) by Klemen@Haxor).
- Added fixes for DE algorithms for the new interface ([2800e0c](https://github.com/NiaOrg/NiaPy/commit/2800e0c4ddc220ef04671025538cd50ce1f0fd3b) by Klemen@Haxor).
- Added fixes for CSO algorihm for the new interface ([483283c](https://github.com/NiaOrg/NiaPy/commit/483283c427257cebe25911e0173277efa5895b19) by Klemen@Haxor).
- Added fixes for CS algorithm for the new interface ([b642ed2](https://github.com/NiaOrg/NiaPy/commit/b642ed25e7aaa5984a24030ec308774728c5382b) by Klemen@Haxor).
- Added fixes for CRO algorihtm for the new interface ([114f9a7](https://github.com/NiaOrg/NiaPy/commit/114f9a7f943102c661d64a851898ac055018aff6) by Klemen@Haxor).
- Added fixes for CA algorithm for the new interface ([1444601](https://github.com/NiaOrg/NiaPy/commit/1444601bc30e7616646175740975129fa570ea5d) by Klemen@Haxor).
- Added fixes for BEA algorithm for new interface ([3adc417](https://github.com/NiaOrg/NiaPy/commit/3adc417f313475f7eba697ea2309d36816472d22) by Klemen@Haxor).
- Added fixes for BA algorithm for new interface ([97e5a14](https://github.com/NiaOrg/NiaPy/commit/97e5a14b807f25329a52e9f37169bf313c03de3c) by Klemen@Haxor).
- Added fixes for PSO algorihm and added new PSO algorithms to the framework ([e83f545](https://github.com/NiaOrg/NiaPy/commit/e83f5451e58f59ab6b5c91ca135e951c7a20d86b) by Klemen@Haxor).
- Added pylint to the makefile ([416d91a](https://github.com/NiaOrg/NiaPy/commit/416d91a25197dee0f2e588798523a3b1b32db5fd) by Klemen@Haxor).
- Added documentation to the benchmarks ([fcafc4f](https://github.com/NiaOrg/NiaPy/commit/fcafc4f58f6398bee4c234434c7ceb3d84066d16) by Klemen@Haxor).
- Added documentation to benchmarks ([e5f534c](https://github.com/NiaOrg/NiaPy/commit/e5f534c079504227edd90fd011dc9512f6f2a18b) by Klemen@Haxor).
- Added some fixes for test functions ([0988707](https://github.com/NiaOrg/NiaPy/commit/0988707cc01dc45d2980c0bb80643f8c48fc84ee) by Klemen@Haxor).
- Added documentation to the ackley funciton ([f9b2830](https://github.com/NiaOrg/NiaPy/commit/f9b283079a57678bd09321fcd184c92c674f9de9) by Klemen@Haxor).
- Added some fixes for alpine function ([03cea49](https://github.com/NiaOrg/NiaPy/commit/03cea4938a7817ebbb6536e1c8fa494323314f32) by Klemen@Haxor).
- Added fixes for ackley function ([6fae029](https://github.com/NiaOrg/NiaPy/commit/6fae029946987c49a63bfadaa75653f435f03e57) by Klemen@Haxor).
- Added fixes for benchmark ([0f2ede3](https://github.com/NiaOrg/NiaPy/commit/0f2ede3559c76547c5c88575433c0a7337cc50df) by Klemen@Haxor).
- Added fixes for utility for the task ([b64a370](https://github.com/NiaOrg/NiaPy/commit/b64a370a30b71603e3e7931566dc681691499899) by Klemen@Haxor).
- Added some fixes for arg parser ([a20be4a](https://github.com/NiaOrg/NiaPy/commit/a20be4a897a499d1204b334a0db3e6837b7d404d) by Klemen@Haxor).
- Added some fixes for runner test ([f2b9f8d](https://github.com/NiaOrg/NiaPy/commit/f2b9f8d90a3f1428cac5525265b559638f28420f) by Klemen@Haxor).
- Added import fix ([d1561c2](https://github.com/NiaOrg/NiaPy/commit/d1561c2f68b75109b8b06bbab245eb4c46a846a6) by Klemen@Haxor).
- Added firxes for utiliy test ([387bffb](https://github.com/NiaOrg/NiaPy/commit/387bffb208085fdd925dc6647a16d5a7f9bd9907) by Klemen@Haxor).
- Added fixes for buld ([e48f50a](https://github.com/NiaOrg/NiaPy/commit/e48f50a7bebef682fc1fc27797bf9ede06613b89) by Klemen@Haxor).
- Added some fixes for return ([a72cb7d](https://github.com/NiaOrg/NiaPy/commit/a72cb7d98f28eb9cbde2d100a6e867a7a23667e8) by Klemen@Haxor).
- Added fix for cyclic import ([5829e33](https://github.com/NiaOrg/NiaPy/commit/5829e33f79b93fa2093655b44e633923d774bf57) by Klemen@Haxor).
- Added fixes for SA algorithm for new interface ([97664c7](https://github.com/NiaOrg/NiaPy/commit/97664c7e76cd83a9d758431b6e185634578f5cb2) by Klemen@Haxor).
- Added fixes for NMM algorithm for new interface ([26910e7](https://github.com/NiaOrg/NiaPy/commit/26910e70188ce6317198c90f863000dc89d0fd41) by Klemen@Haxor).
- Added fixes for HC algorithm for new interface ([2641219](https://github.com/NiaOrg/NiaPy/commit/264121937c79bf7316a36fdab9d87ba1d19f8edf) by Klemen@Haxor).
- Added fixes for ASO algorithm for new interface ([1715bcd](https://github.com/NiaOrg/NiaPy/commit/1715bcd12393473c7da4358283eb495792e643b5) by Klemen@Haxor).
- Added new development algorithm ([fcad87d](https://github.com/NiaOrg/NiaPy/commit/fcad87daea504fe0d3418ac1ede9d3db284ca384) by Klemen@Haxor).
- Added development versions of two algorithms ([7e04413](https://github.com/NiaOrg/NiaPy/commit/7e044138aa204fd57734c5a4828c20543991eeb4) by Klemen@Haxor).
- Added fixes for jDE algorithm for new interface ([61e0bd5](https://github.com/NiaOrg/NiaPy/commit/61e0bd5c365ffe33846a815e23680d0f10ea1de7) by Klemen@Haxor).
- Added fixes for HDE algorithms for new interface ([0b75d5d](https://github.com/NiaOrg/NiaPy/commit/0b75d5d60fbad6d67bb2a1514371b814e19c3c3c) by Klemen@Haxor).
- Added fixes for HBA algorithm for new interface ([6fe0f24](https://github.com/NiaOrg/NiaPy/commit/6fe0f24c226785dbb1a454824d4eeb0a4be03aec) by Klemen@Haxor).
- Added development versions of algorithms to package ([9748819](https://github.com/NiaOrg/NiaPy/commit/9748819847725c9348b74ffc8b446e5185298166) by Klemen@Haxor).
- Added fixes for ABC algorithm for new interface ([9a6bdfd](https://github.com/NiaOrg/NiaPy/commit/9a6bdfdda83f79414379c3dc593a3217176eaa15) by Klemen@Haxor).
- Added some samll updates for error reporting and some other fixes ([194774e](https://github.com/NiaOrg/NiaPy/commit/194774e8b6560711cf1a44559add1681d154c054) by Klemen@Haxor).
- Added updated test case for algorithms ([74859ec](https://github.com/NiaOrg/NiaPy/commit/74859ec48f8f32d9441df463565ebcadf7c4bc52) by Klemen@Haxor).
- Added updated algorithm interface ([769da15](https://github.com/NiaOrg/NiaPy/commit/769da153f74d7ce164cd01b9a845d070d4e3988f) by Klemen@Haxor).
- add 3.8 python version to CI ([31014c2](https://github.com/NiaOrg/NiaPy/commit/31014c20d041f2c5ee665b8a31f656c30d57ec7f) by Grega Vrbančič).
- Added Cat Swarm Optimization algorithm (#216) ([a49e283](https://github.com/NiaOrg/NiaPy/commit/a49e283fb3346546f5e37a1eb64235e49b92d06a) by mihaelmika).
- added CS example in README ([428a1f2](https://github.com/NiaOrg/NiaPy/commit/428a1f239078df348eca50740369d1450faa2ff1) by firefly-cpp).
- Added fixes for fpa ([179f6e8](https://github.com/NiaOrg/NiaPy/commit/179f6e81f20c908637d791a0355c7185cbbe2713) by Klemen Berkovic).
- Added fix for python 2.7.15 ([10a48fb](https://github.com/NiaOrg/NiaPy/commit/10a48fb5908f55135c7851f8045a515768243cfc) by KlemenLapTop).
- Added new version of files with fixes. ([b520f7f](https://github.com/NiaOrg/NiaPy/commit/b520f7f9592dc28daec393d5daed2d30c3d5b88d) by KlemenLapTop).
- Added fixes for python2 ([590a330](https://github.com/NiaOrg/NiaPy/commit/590a33016da4cd0d92f64170f5167dd28cab5467) by KlemenLapTop).
- Added new version of file ([1e671df](https://github.com/NiaOrg/NiaPy/commit/1e671df861960d9c4e59c01209affa85046139d4) by Klemen Berkovic).
- Added fixes for pylint ([db47fd9](https://github.com/NiaOrg/NiaPy/commit/db47fd9653797615f6a63ef698234bff53ad47a8) by Klemen Berkovic).
- Added new version of flies ([4f93edf](https://github.com/NiaOrg/NiaPy/commit/4f93edf3ace976902f4fb348135811c21e12e497) by Klemen Berkovic).
- Added fixes ([e9aa5ef](https://github.com/NiaOrg/NiaPy/commit/e9aa5ef2d2ce16bcb663c69e2e10f47612964e4e) by KlemenLapTop).
- Added fixes for documentation, algorithms and tests ([7c82353](https://github.com/NiaOrg/NiaPy/commit/7c823530c9649da9266c5fff19c2c75292c3776f) by Klemen Berkovic).
- Added new version of files ([40644e8](https://github.com/NiaOrg/NiaPy/commit/40644e88c789057fbd651ef85ee5ff58249deae7) by KlemenLapTop).
- Added new versions of files. ([71efc4f](https://github.com/NiaOrg/NiaPy/commit/71efc4f78efce7a1837c30344edd3fc06410f345) by Klemen Berkovic).
- Added new version of files. ([041b18f](https://github.com/NiaOrg/NiaPy/commit/041b18f021ef244223790d30927012c4603ce1a2) by Klemen Berkovic).
- Added new version of file. ([2822e07](https://github.com/NiaOrg/NiaPy/commit/2822e07f76ac98e67d656aa944db8088abd64007) by Klemen Berkovic).
- Added fixes for ABC algorithm. ([fa792b6](https://github.com/NiaOrg/NiaPy/commit/fa792b62618955767daa23d8fb5db3bebda08ecb) by Klemen Berkovic).
- Added documentation fixes and new fixes for new population initialization. ([bfee01b](https://github.com/NiaOrg/NiaPy/commit/bfee01beef0e5330153115e6d870a57fdb4377c3) by KlemenLapTop).
- Added new documentation and fixes for new interaface used. ([043616b](https://github.com/NiaOrg/NiaPy/commit/043616b8f235b032336bbb1a0cff1d940c5ed810) by KlemenLapTop).
- Added new doumentation strigs and some fixes ([92aa1b4](https://github.com/NiaOrg/NiaPy/commit/92aa1b4a2f1cf52280f874c72f3ab7414936d3de) by KlemenLapTop).
- Added new fixes and documentation ([75f5f51](https://github.com/NiaOrg/NiaPy/commit/75f5f516b2a78d52a1a9f89ae55772bf5a6bf1be) by Klemen Berkovic).
- Added new documentation strings ([094f7e3](https://github.com/NiaOrg/NiaPy/commit/094f7e377ca8f03dfacc584ffcacdbc453df2762) by KlemenLapTop).
- Added documentations ([b4fdf79](https://github.com/NiaOrg/NiaPy/commit/b4fdf79eb7f8416799992764cbfdb7d5a69f589d) by Klemen Berkovic).
- Added new documentation fixes ([bc07a15](https://github.com/NiaOrg/NiaPy/commit/bc07a15d847f1f047dc5c00d3d3576cfd11b8582) by KlemenLapTop).
- Added new docoumentation and some fixes to algorithms ([0b649bc](https://github.com/NiaOrg/NiaPy/commit/0b649bc4a7ad0d21db2a5fb2b971f84c5c9e3680) by Klemen Berkovic).
- Added fixes for new Algorithm interface ([fa78942](https://github.com/NiaOrg/NiaPy/commit/fa78942d3e6ee2c8faf6cd8352fa7d43dd88c8de) by KlemenLapTop).
- Added fixes for new interface with genrator ([02f6ef1](https://github.com/NiaOrg/NiaPy/commit/02f6ef103c8db6db2c3e4de97b2161d6a28a9b60) by KlemenLapTop).
- Added fixes for new interface ([f70b0ea](https://github.com/NiaOrg/NiaPy/commit/f70b0ea047357f0d8830f56f2854fb5059be38e7) by KlemenLapTop).
- Added fixes to main interfaces so now we use generator ([2201eb3](https://github.com/NiaOrg/NiaPy/commit/2201eb374ef1a9ec8997c08fc971692900387ae2) by KlemenLapTop).
- Added fixes for yiealding and population initialization ([3c759ed](https://github.com/NiaOrg/NiaPy/commit/3c759ed26d1a849c3675cc37afd834b91d1cf825) by KlemenLapTop).
- Added fix for maximization ([468e040](https://github.com/NiaOrg/NiaPy/commit/468e0407685d1a0bf5d529cab41654629dea252a) by KlemenLapTop).
- Added some fixes ([709fca0](https://github.com/NiaOrg/NiaPy/commit/709fca0cdd170db451685139f4e5aa726a66877a) by Klemen_HomeHome_Home).
- Added fix based on tests ([a0befa8](https://github.com/NiaOrg/NiaPy/commit/a0befa83fb2ce426f27ba39916cce9b5a5802aa9) by Klemen_HomeHome_Home).
- Added new alogithm ([1257d52](https://github.com/NiaOrg/NiaPy/commit/1257d52219afe2fee4c122e85f48b3c3cb58c609) by Klemen Berkovic).
- Added pylint fixes ([fe2a83b](https://github.com/NiaOrg/NiaPy/commit/fe2a83b697736568a32d4c4a813254e0bc4edd23) by Klemen).
- Added new task and fix of parameters for DE algorith ([7897e7b](https://github.com/NiaOrg/NiaPy/commit/7897e7bc4ff7fe7c27a5431280390707af4ce4c6) by Klemen Berkovic).
- Added missing files ([d1d2c74](https://github.com/NiaOrg/NiaPy/commit/d1d2c745aeeb09f9329b9e3f219235970c15c4fa) by Klemen Berkovic).
- Added fixes for some algoritms ([64357ae](https://github.com/NiaOrg/NiaPy/commit/64357ae450ee2659d353a503e8438aeed81c07eb) by Klemen Berkovic).
- add scandir dev dependency (#176) ([e2b9f76](https://github.com/NiaOrg/NiaPy/commit/e2b9f76059b1aa408274c552519d5943bdf9fa6c) by Grega Vrbančič).
- Added pydocstyle fixes ([f8c2da9](https://github.com/NiaOrg/NiaPy/commit/f8c2da93fb69388f2e01111618272b4c30a53a81) by Klemen).
- Added missing space between operator ([224b2c4](https://github.com/NiaOrg/NiaPy/commit/224b2c48d6093981dae3290cf817a7e0a65b1f3d) by Klemen).
- Added new fixses for pylint ([038d95e](https://github.com/NiaOrg/NiaPy/commit/038d95ed5f6aee10a66003d237620185912b695f) by Klemen).
- Added small fixes for pycodestyle ([fc7ba6c](https://github.com/NiaOrg/NiaPy/commit/fc7ba6c48ae1c8de18193d315d8b45e4d6e291ed) by Klemen).
- Added fixes for pylint errors and warnings ([63569ae](https://github.com/NiaOrg/NiaPy/commit/63569ae90d9b44357fafdc20a666a973ab5d210f) by Klemen).
- Added fixes for new algorithms ([f98d68d](https://github.com/NiaOrg/NiaPy/commit/f98d68dd0efd8978db635abcbf2dc2ddca8cbc35) by Klemen).
- Added CS algorithm and test for this algorithm ([c16ad16](https://github.com/NiaOrg/NiaPy/commit/c16ad16110ec981b0ba0b315c2caf6e13e29f33c) by Klemen Berkovic).
- Added new CRO algorithm with tests for this algorithm ([5c5a885](https://github.com/NiaOrg/NiaPy/commit/5c5a885267cfe6664fd9a8d3ca51199a0a5c665b) by Klemen Berkovic).
- Added iterations counter to some of the algorithms ([08dfff6](https://github.com/NiaOrg/NiaPy/commit/08dfff60d9c4fe7d68e9d431f6ff9358e7781442) by Klemen).
- Added fixes for stopping conditions ([c7ee5be](https://github.com/NiaOrg/NiaPy/commit/c7ee5be49be552f528c6e7a7ce46c55e425c1215) by Klemen).
- Added stopping conditions ([6fc77f9](https://github.com/NiaOrg/NiaPy/commit/6fc77f9597762ebeac51d9274c10bda712768b3e) by Klemen).
- added package ([26f6196](https://github.com/NiaOrg/NiaPy/commit/26f61962747a24e2a81efdecc8deb5fc5aa928bf) by firefly-cpp).
- added mfo to readme ([a05c979](https://github.com/NiaOrg/NiaPy/commit/a05c9799ac4ce3fb2ff0f0893f2bf7087977f536) by kivancguckiran).
- added moth flame optimizer ([8cd6586](https://github.com/NiaOrg/NiaPy/commit/8cd6586a24630cd206fe73b8984edc2589abfa3e) by kivancguckiran).
- Add conda recipe ([27d19af](https://github.com/NiaOrg/NiaPy/commit/27d19af26186be27ba0fb09059e210e13fb3dd1b) by GregaVrbancic).
- Added new tests ([0e36e41](https://github.com/NiaOrg/NiaPy/commit/0e36e41abc49a37fa6cece5895cb714a86c5e537) by Klemen).
- Added python 3.7 environment to build systems ([cd372af](https://github.com/NiaOrg/NiaPy/commit/cd372afa940ce162cb7245e6ca3de646c5a6b435) by Klemen).
- Added dependencie for python environment ([887ee7b](https://github.com/NiaOrg/NiaPy/commit/887ee7b53cff07537cc52665cf00544dbe162f3c) by Klemen).
- Added dependecies ([376620f](https://github.com/NiaOrg/NiaPy/commit/376620ff105262568d4847f30d821b0a27384098) by Klemen).
- Added fixes for algorithms and added new tests ([56eba2a](https://github.com/NiaOrg/NiaPy/commit/56eba2a11d0249f9080334d0a9b63a27f0e8de67) by Klemen).
- Added authos for new algorithms and some algorithm fixes ([464efad](https://github.com/NiaOrg/NiaPy/commit/464efad069820d245a453c58fd871eadfff0c504) by Klemen).
- Added new interfaces for scaling the task ([fcc03ac](https://github.com/NiaOrg/NiaPy/commit/fcc03ac9036ea2773f5dadab5766a41dd8f2dcef) by Klemen).
- Added fixes for algorithms and new implementations of new algorithms ([feaf5bf](https://github.com/NiaOrg/NiaPy/commit/feaf5bfc4c29eb45894057f4d208cc0e65551640) by Klemen).
- Added new test cases ([a0ad8da](https://github.com/NiaOrg/NiaPy/commit/a0ad8da5e48595a8fcb39c61ea2c08e0298f244f) by Klemen).
- Added tests ([6f7b8fa](https://github.com/NiaOrg/NiaPy/commit/6f7b8fa80db5a76f5e9882e7cc10b529c96c3994) by Klemen).
- Added multiple seed option ([fc29c13](https://github.com/NiaOrg/NiaPy/commit/fc29c1301b534a11c182f366ae7076e20a4d1b38) by Klemen).
- Added implementation of hybrid algorithm ([35745e3](https://github.com/NiaOrg/NiaPy/commit/35745e35e84004179346c72c988171c1ffd7d30b) by Klemen).
- Added names of benchmarks ([16e0f40](https://github.com/NiaOrg/NiaPy/commit/16e0f400b5a0134edc7bde77566c7fe38092ed3a) by Klemen).
- Added fix for version testing ([079ca9b](https://github.com/NiaOrg/NiaPy/commit/079ca9bab6129b0074258962ad9db666f4b0efd9) by Klemen).
- Added new benchmark functions and added fixes ([774c9a8](https://github.com/NiaOrg/NiaPy/commit/774c9a8f423ef8e73f075195486e6c1255f66f7e) by Klemen).
- Added new Hybrid algorithms ([b6c50ed](https://github.com/NiaOrg/NiaPy/commit/b6c50edb526cfc37663f43e56f1599e2df28c876) by Klemen).
- Added fixes for new location of argparser ([2008541](https://github.com/NiaOrg/NiaPy/commit/2008541853a88ace0ff40da752f84230f3ee82c1) by Klemen).
- Added interface static method for getting name ([e5ff6e6](https://github.com/NiaOrg/NiaPy/commit/e5ff6e6e72a18f499dda8d57fcbb1b0f1e5b895e) by Klemen).
- Added algorithm fix and fix cli parser ([eb14da1](https://github.com/NiaOrg/NiaPy/commit/eb14da1bf6464cf02533b56f642dc2456c177cf6) by Klemen).
- Added CEC2014 and CEC2015 competitions ([89b952e](https://github.com/NiaOrg/NiaPy/commit/89b952e5674bd4c19ac71a8671d57ced5837ab32) by Klemen).
- added test algorithm ([f327d79](https://github.com/NiaOrg/NiaPy/commit/f327d79ed13c5003d7abffa40aefb7f1b5323219) by Klemen).
- Added cec14 data and test functions ([8a80036](https://github.com/NiaOrg/NiaPy/commit/8a80036957c7b80ceaa833ad45a3677a8c9d8627) by Klemen).
- Added full implementation of CMA-ES ([c6f3dcc](https://github.com/NiaOrg/NiaPy/commit/c6f3dcc11888d94cb9f1b58c2ee8567b7b9a61f4) by Klemen).
- Added CMA-ES algorithm ([62b33b5](https://github.com/NiaOrg/NiaPy/commit/62b33b59dd15f78aec3871b20a7a4b6c277ac43d) by Klemen).
- Added run example for simulated annealing ([e7e6888](https://github.com/NiaOrg/NiaPy/commit/e7e68880c3d929a76711370e3490eb9b04b8d90e) by Klemen).
- add docs dependency ([5078413](https://github.com/NiaOrg/NiaPy/commit/5078413d5e0d324b0db9a985c5db5d1d35830891) by GregaVrbancic).
- add missing dependences in Pipfile. add documentation section in the docs. add other algorithms packackage to the documentation ([753636d](https://github.com/NiaOrg/NiaPy/commit/753636db504df615c2c1d9285f9af035115de4fa) by GregaVrbancic).
- Added new ASO algorithm and added fix for FA algorithm ([78ccfd0](https://github.com/NiaOrg/NiaPy/commit/78ccfd046ed873de5f41f05db70bc68e643eae23) by Klemen).
- Added dependencies for coverage ([d3e9181](https://github.com/NiaOrg/NiaPy/commit/d3e91818ed5c80ef6f3ff2c0e1ad96c22be85602) by Klemen).
- added coverage dependencies ([4297bfd](https://github.com/NiaOrg/NiaPy/commit/4297bfd1b015c51bfd654846e7728718fa9e824c) by Klemen).
- Added Gravitational search algorithm ([88821a2](https://github.com/NiaOrg/NiaPy/commit/88821a28b5407aebe1a55517b629576c00d3c3c8) by Klemen).
- Added new examples. ([3706b6b](https://github.com/NiaOrg/NiaPy/commit/3706b6bfb6e88e534782f166e96959f1d1254ce0) by Klemen).
- Added fixses for ES1p1 algorithm for python2 ([d087755](https://github.com/NiaOrg/NiaPy/commit/d0877559fca014ffd41dff4e671a73e9e6494c5e) by Klemen).
- Added new dependencies and some Makefile fixes ([6e20425](https://github.com/NiaOrg/NiaPy/commit/6e204253d42f3660424b4dd001b1752ad6fb1c68) by Klemen).
- Added new tests and code style fix ([93f4cfe](https://github.com/NiaOrg/NiaPy/commit/93f4cfe474351a06ce530dc909a5b49b0bf7db34) by Klemen).
- Added jde with population reduction ([6c0a21f](https://github.com/NiaOrg/NiaPy/commit/6c0a21f3c65790e43da3cf531bfe299bc75f9947) by Flyzoor).
- Added implementation of MTSv1 algorithm ([3c9295a](https://github.com/NiaOrg/NiaPy/commit/3c9295a32d7753ae02c4bb4352687de9baf2b3a8) by Klemen).
- added to list of Contributors ([efdc701](https://github.com/NiaOrg/NiaPy/commit/efdc7015be8e5b005a38195b91863e903bbc196a) by Flyzoor).
- added IHC and SA algorithms ([f1d780d](https://github.com/NiaOrg/NiaPy/commit/f1d780deea83535de0fc3729551089cb4e18a78d) by Flyzoor).
- Added hillclimb and simulated anealing ([bfcc001](https://github.com/NiaOrg/NiaPy/commit/bfcc001a8e2ef5c348d2c91f3ee74721c0c5e97a) by jan.popic).
- Added MTS algorithm ([f25d3c3](https://github.com/NiaOrg/NiaPy/commit/f25d3c3cc50b5a16d25e34d2fd440fa9cadd5bc1) by Klemen).
- Added new NMM algorithm ([bbdb2e2](https://github.com/NiaOrg/NiaPy/commit/bbdb2e2276d823b7dafaffb96ff9fe0fd62e9137) by Klemen).
- Added new tests, fixes for pylint and fixes for algorithms ([b444b9f](https://github.com/NiaOrg/NiaPy/commit/b444b9fea9127e595e7206f97e3a9dee1ae47803) by Klemen).
- Added new dymFWA algorithm ([cfb739b](https://github.com/NiaOrg/NiaPy/commit/cfb739bd5247aa14fb6de7bc00061fbdbc89635e) by Klemen).
- Added new algorithm FWA and EFWA ([5413454](https://github.com/NiaOrg/NiaPy/commit/5413454623221f3cae325b1c7e66dd53c5fc09f7) by Klemen).
- Added matlab code implementation for KH algorithm ([414d523](https://github.com/NiaOrg/NiaPy/commit/414d523ce5a0b9c0db1f9aaa889c64b1ae209dd6) by Klemen).
- Added new fixes and implementation from matlab. ([f60645b](https://github.com/NiaOrg/NiaPy/commit/f60645b48fac85ed977b5b5a99fb186b8683a075) by Klemen).
- Added random generators to Algorithm ([65c200f](https://github.com/NiaOrg/NiaPy/commit/65c200f1ec416d00771e62694fb6443d2b1e73eb) by Klemen).
- Added Krill herd alogrithm ([9a088ff](https://github.com/NiaOrg/NiaPy/commit/9a088ffba4e10b706d22cb2021f3abf5cfe0dca6) by Klemen).
- Added option for maxsimization of objective function ([1b0ef65](https://github.com/NiaOrg/NiaPy/commit/1b0ef65d4b9aa3212d2107884b4af182087cede0) by Klemen).
- Added new  examples in benchmark functions ([78a604e](https://github.com/NiaOrg/NiaPy/commit/78a604ee3ad4936c35b244e6684af14e96077989) by Klemen).
- Added new test function and tests for them ([20a8a00](https://github.com/NiaOrg/NiaPy/commit/20a8a008082d9748734108af6f5144a08bfca616) by Klemen).
- Added some new selection operators for GA ([8d9d998](https://github.com/NiaOrg/NiaPy/commit/8d9d9982bd64933a8167d821dc2d8aec95ed8c7d) by Klemen).
- Added new test funcitons ([54d3185](https://github.com/NiaOrg/NiaPy/commit/54d3185941b30caf5d20842d79f80d6aa7b39a41) by Klemen).
- Added Glowworm Swarm Optimization algorithm with fixes ([4a80bcd](https://github.com/NiaOrg/NiaPy/commit/4a80bcd18bfcf74d0befb4692172d22a27df8146) by Klemen).
- Added new algorinh SCA and added some fixes for tests ([3439628](https://github.com/NiaOrg/NiaPy/commit/3439628e300f72c3f5c8fba3ceee33a26f875910) by Klemen).
- Added new class for population idividual ([7fe2385](https://github.com/NiaOrg/NiaPy/commit/7fe2385f1f6d7e9cacdd933843a622f9285e3457) by Klemen).
- Added Evolution Strategy algorith ([0076a37](https://github.com/NiaOrg/NiaPy/commit/0076a37469918088b3ac06622170a32d46f9b41f) by Klemen).
- Added new task for ploting and printing solutions of the algorithm run ([c305277](https://github.com/NiaOrg/NiaPy/commit/c305277ff4df90cc5541250abc9f6422d4beb247) by Klemen).
- Added MKEv3 algorithm and new tests ([45ed378](https://github.com/NiaOrg/NiaPy/commit/45ed3782017769ed6fb6234055ebfe9607324c53) by Klemen).
- added some mkev3 implementaation ([3c3bcb5](https://github.com/NiaOrg/NiaPy/commit/3c3bcb55fb2c1b8075ea973951978595b2910745) by Klemen).
- Added new algorithm ([9b38024](https://github.com/NiaOrg/NiaPy/commit/9b380244f3a3a7586f88d0b535a234246bc478e2) by Klemen).
- Added new mutation stategy for DE algorithm. ([da61277](https://github.com/NiaOrg/NiaPy/commit/da61277bc64ed50c4fc8e222318bf0fc62886251) by Klemen).
- Added new interface implementation ([dfa20de](https://github.com/NiaOrg/NiaPy/commit/dfa20de2584e100d99fbe75bca466e5857577b48) by Klemen).
- Added Algorithm implementation to ArtificialBeeColonyAlgorithm and test fixes ([4da4f79](https://github.com/NiaOrg/NiaPy/commit/4da4f791a1b39996782c8b2c2d530f4ec2dd7867) by Klemen).
- Added pylint disable settings ([7787e53](https://github.com/NiaOrg/NiaPy/commit/7787e5395068b8ea779ff238f6b2243737841b3b) by Klemen).
- Added new benchmark functions and test for new benchmark functions ([4298ef7](https://github.com/NiaOrg/NiaPy/commit/4298ef786936bd758456232b52dae8b096540d1a) by Klemen).
- Added new alogorithms to algorithm factory ([bb88610](https://github.com/NiaOrg/NiaPy/commit/bb88610cd14658030fe949df6b68ae48aac1be9d) by Klemen).
- Added new algorih with run example and tests for the algorithm ([8ccb4ef](https://github.com/NiaOrg/NiaPy/commit/8ccb4ef1eb6599da542f1f5622e0ac0c8802989f) by Klemen).
- Added camel algorithm with run example and tests for the algorithm ([5aefddd](https://github.com/NiaOrg/NiaPy/commit/5aefdddad5858bc2a7c8aa34ed516ceb9827fa82) by Klemen).
- Added new algoritm interface, added new test class and added new commiters ([fc8b5a1](https://github.com/NiaOrg/NiaPy/commit/fc8b5a11ff48213a67421009e92f59d86dfcd4d8) by Klemen).
- Added visualization for run_fa.py ([3c55ba9](https://github.com/NiaOrg/NiaPy/commit/3c55ba9f6cf7fda8c87127aab92fafd2dba591b6) by rhododendrom).

### Fixed

- Fixed flake8 versions ([85f1531](https://github.com/NiaOrg/NiaPy/commit/85f1531dfc4f2816ff5d418bf85febb0b8fe2e0b) by zStupan).
- Fix error loa.py ([ef77b5e](https://github.com/NiaOrg/NiaPy/commit/ef77b5e62cb867db910dc0695a0ca0711876b791) by AljoM).
- Fixed bug ([4e9afb4](https://github.com/NiaOrg/NiaPy/commit/4e9afb4a601303482a2296d5943fb0058f8a1934) by zStupan).
- Fixed csendes function. ([8b0c2d8](https://github.com/NiaOrg/NiaPy/commit/8b0c2d8ff16b1c9243424282c60f52c43a790974) by zStupan).
- fixed docs ([cb40a46](https://github.com/NiaOrg/NiaPy/commit/cb40a460d88c11981f6a0346c84be7170292b8c8) by zStupan).
- fixed maximization ([ba3d8aa](https://github.com/NiaOrg/NiaPy/commit/ba3d8aaf567a3e7333aa8b072748ae39d6516e20) by zStupan).
- Fixed Maximization (#329) ([a8efe76](https://github.com/NiaOrg/NiaPy/commit/a8efe76bbab1293d2d2876262acd29290fdd97b7) by zStupan).
- Fix typo in jade.py (#324) ([616b4eb](https://github.com/NiaOrg/NiaPy/commit/616b4eb0b45b9e429088157d3ea823e19f86e888) by Ikko Ashimine). Co-authored-by: Grega Vrbančič <grega.vrbancic@gmail.com>
- Fix detection of two digit Python version ([da2924f](https://github.com/NiaOrg/NiaPy/commit/da2924f57a88dd1e13e882eae23d82f2afa024a1) by Tomas Hrnciar).
- Fixed import error. ([09a6e7f](https://github.com/NiaOrg/NiaPy/commit/09a6e7f9c1d55788864bf962fc08ce596d000862) by zStupan).
- fixed linter errors ([bd75cf6](https://github.com/NiaOrg/NiaPy/commit/bd75cf656d66cf34a1825bcde3d908298800dfb7) by zStupan).
- fixed imports ([ff1317a](https://github.com/NiaOrg/NiaPy/commit/ff1317a832a3da34ab9cc9e89e7d9f217295f745) by zStupan).
- fixed error in _is_main_process_or_thread ([9f086db](https://github.com/NiaOrg/NiaPy/commit/9f086db4b37d6776b7496a0857da20412e9aed2b) by zStupan).
- fixed linting error ([716bace](https://github.com/NiaOrg/NiaPy/commit/716baceb6b88222d02f1a853a076d4671955f3cd) by zStupan).
- fixed run method ([1613f5e](https://github.com/NiaOrg/NiaPy/commit/1613f5ea883ef952907def626814f98dd30236b0) by zStupan).
- Fix flake8 Linting ([75f4029](https://github.com/NiaOrg/NiaPy/commit/75f40298b8506a276ed96918f8e4502ffb67392d) by Francisco J. Solis).
- Fixed ASO warnings ([7dc6d55](https://github.com/NiaOrg/NiaPy/commit/7dc6d55d0674c100a4aa0bc054264e65410dc1bd) by Francisco J. Solis).
- Fixed JADE algorithm ([c31a243](https://github.com/NiaOrg/NiaPy/commit/c31a243a5aa1e6b570ca49827e0d3b9733caa87e) by Francisco J. Solis).
- Fixed FA warnings ([e5c753f](https://github.com/NiaOrg/NiaPy/commit/e5c753fc496e5cd9da0f8023cf393e69a0349881) by Francisco J. Solis).
- Fixed ES warnings ([00aa68b](https://github.com/NiaOrg/NiaPy/commit/00aa68b7e251448c7c8bbe174fcf9ea3c047d020) by Francisco J. Solis).
- Fixed bug in Algorithm.runYield (#295) ([fed55ba](https://github.com/NiaOrg/NiaPy/commit/fed55bacb48e94351cdc7feca168e986beb575e9) by zStupan).
- Fixed BFOA implementation ([1bd84b9](https://github.com/NiaOrg/NiaPy/commit/1bd84b9517fb0993a030bd654a531936c06da752) by zStupan).
- Fixed spelling mistake in BFOA test ([194117d](https://github.com/NiaOrg/NiaPy/commit/194117dc3d9c61bcdd0dcac262a430ff2cc4eaf0) by zStupan).
- Fixed bug in AlgorithmTestCase.test_algorithm_run method where test would fail if nGEN or nFES were provided as arguments ([cffd57e](https://github.com/NiaOrg/NiaPy/commit/cffd57e8f331ffeb7b00c3cc63493f9aca0c7706) by zStupan).
- fix dependecy problems ([29440ba](https://github.com/NiaOrg/NiaPy/commit/29440baf26655d002a3b8877d3c6d7b0b9376c0a) by Grega Vrbančič).
- Fixed some LaTeX formulas (#279) ([d362d8c](https://github.com/NiaOrg/NiaPy/commit/d362d8cb051fc69b9a199cfba7f754c370c1006a) by sisco0).
- Fixed some latex related errors ([e929187](https://github.com/NiaOrg/NiaPy/commit/e92918779221b1f61728178d04b3f85a87d2687e) by Francisco J. Solis-Munoz).
- Fixing issues related to tests at infinity benchmark and NPAging DE. (#267) ([cea3b5f](https://github.com/NiaOrg/NiaPy/commit/cea3b5f1917a60cc39b4ac5552e58524a53dbe97) by sisco0).
- Fixing proportional function for ANpDETestCase ([365c24e](https://github.com/NiaOrg/NiaPy/commit/365c24e47bc52260c42f0e0b619f29b13a443996) by Francisco J. Solis-Munoz).
- Fix setup.py io ([b53a41f](https://github.com/NiaOrg/NiaPy/commit/b53a41f168b35a867a2569f7ad3e9856e1922c62) by Grega Vrbančič).
- Fix encoding issue ([cc4ce62](https://github.com/NiaOrg/NiaPy/commit/cc4ce627ca5881560569b2108c609560dbe62878) by Grega Vrbančič).
- Fix build_description, update README.rst ([d9be406](https://github.com/NiaOrg/NiaPy/commit/d9be406dd0e35016d9dbc475b5ba7bf4190122c9) by Grega Vrbančič).
- Fix ([0c877b3](https://github.com/NiaOrg/NiaPy/commit/0c877b3d818dde8673f5abaff7df752c18fcf2bb) by Grega Vrbančič).
- Fix typo ([1c81db5](https://github.com/NiaOrg/NiaPy/commit/1c81db55f0afa7993bd0b7ff6d1aa03f7279ef0b) by Grega Vrbančič).
- Fix runner exports (#254) ([fbcd30b](https://github.com/NiaOrg/NiaPy/commit/fbcd30b9f10e0c9d3378b0cc3db339e31e743ffb) by Grega Vrbančič).
- Fix GWO maximization ([19a69bb](https://github.com/NiaOrg/NiaPy/commit/19a69bb5e39db9d6a853ac34544734dbc1043b21) by Grega Vrbančič).
- Fix docs styles ([70589cc](https://github.com/NiaOrg/NiaPy/commit/70589cc2139d8ee75af6192940ccee3566a52665) by Grega Vrbančič).
- Fix algorithm utility to work with python2 and add tests ([b69dda7](https://github.com/NiaOrg/NiaPy/commit/b69dda740b5be4c7b239028d18ca79ac3dc4a869) by Grega Vrbančič).
- Fix for python 2.7 ([40ab52f](https://github.com/NiaOrg/NiaPy/commit/40ab52f8e3421bbab54a70039ca7e45e81793afb) by Klemen@Haxor).
- Fix unpacking issue ([a93dbeb](https://github.com/NiaOrg/NiaPy/commit/a93dbeb25971c7e5c260791f775ebdea74a7af64) by Grega Vrbančič).
- Fix python2 benchmark instance check ([089ebf7](https://github.com/NiaOrg/NiaPy/commit/089ebf73bccf9c20f0b158f7a7c243fe39f00ca2) by Grega Vrbančič).
- Fix issue with syntax error for python 2.7, add compatibility layer for queue ([d241fe9](https://github.com/NiaOrg/NiaPy/commit/d241fe99f5eeaaa2be8898310252a4f9412873ad) by Grega Vrbančič).
- Fix publish workflow (#236) ([71dfdfb](https://github.com/NiaOrg/NiaPy/commit/71dfdfbd00a4f9bdcead3d7ee243d60e545370c7) by Grega Vrbančič).
- Fix pypi README (#235) ([fa49027](https://github.com/NiaOrg/NiaPy/commit/fa490270df57827b74acd05305c9ceefb071dda8) by Grega Vrbančič).
- Fix bump2version (#234) ([ba42770](https://github.com/NiaOrg/NiaPy/commit/ba427700c17742a9930a721dcaacebcd9a8ec118) by Grega Vrbančič).
- Fix bump2version configuration ([6c73cbc](https://github.com/NiaOrg/NiaPy/commit/6c73cbcfda11539f2bc588793f8d32145ac92a55) by Grega Vrbančič).
- Fix for MTS algorihm for new interface ([d987ec9](https://github.com/NiaOrg/NiaPy/commit/d987ec90565382187e2fcce2f79b81caa69299c1) by Klemen@Haxor).
- Fixes comments in runner.py (#225) ([749dcdb](https://github.com/NiaOrg/NiaPy/commit/749dcdbdc8e08b1bc21ee68d6ac9091eab410f8b) by Grega Vrbančič). Related issues/PRs: [#211](https://github.com/NiaOrg/NiaPy/issues/211), [#211](https://github.com/NiaOrg/NiaPy/issues/211)
- fix comment. replace mutation and crossover with uniform one. (#223) ([ac3fd06](https://github.com/NiaOrg/NiaPy/commit/ac3fd06327018bffa3d1723fe80110d376372939) by Grega Vrbančič).
- fix runner nRuns issue (#222) ([aa984fa](https://github.com/NiaOrg/NiaPy/commit/aa984faf14774a93236c7ef6dd52f9b10d25038c) by Grega Vrbančič).
- Fixed unused import. ([5b1db5e](https://github.com/NiaOrg/NiaPy/commit/5b1db5e5f68512ad0414d4f165f131471fe22ffd) by RokPot).
- fix setup.py ([2999557](https://github.com/NiaOrg/NiaPy/commit/29995577608eeb48a4dd0d1becbfe81a014625a3) by Grega Vrbančič).
- fixed example ([0588f22](https://github.com/NiaOrg/NiaPy/commit/0588f228691a6ae32450319076abb1b1d08d8326) by firefly-cpp).
- Fixes (#203) ([a40ac08](https://github.com/NiaOrg/NiaPy/commit/a40ac08a4c06a13019ec5e39cc137461884928b0) by Klemen).
- fix pyup config ([fc300f0](https://github.com/NiaOrg/NiaPy/commit/fc300f05bd68cd800573afd6f96e6e0399fa6103) by Grega Vrbančič).
- fixed test and replaced todo ([d635cca](https://github.com/NiaOrg/NiaPy/commit/d635cca702578e3eaa462bbbd43d93b86613bf3b) by Luka).
- Fixes ([871bc4e](https://github.com/NiaOrg/NiaPy/commit/871bc4eec4fb036ac5009080a7ba4bf5b1e0347b) by KlemenLapTop).
- fix contributors table ([fd4ba4b](https://github.com/NiaOrg/NiaPy/commit/fd4ba4b85d512fbe29a900da7e08c4cd58a35aaf) by Grega Vrbančič).
- Fixed some DE algorithms ([522b191](https://github.com/NiaOrg/NiaPy/commit/522b19176ef2c0986bdcc8da15126d6283d6b722) by Klemen Berkovic).
- Fix for pylint for python 3.7 ([fb8339f](https://github.com/NiaOrg/NiaPy/commit/fb8339fa6a7dec336ae025cf5fdfd698d43e4d21) by Klemen).
- Fixes for pydocstyle ([7cc574e](https://github.com/NiaOrg/NiaPy/commit/7cc574e4e1438e52f46ab767c81c252e719d0d36) by Klemen).
- Fixes for pylint ([d308ec7](https://github.com/NiaOrg/NiaPy/commit/d308ec7e1dbb5039c1639fe61948b55891aaa539) by Klemen).
- fix scrutinizer python version ([22a09b2](https://github.com/NiaOrg/NiaPy/commit/22a09b2f4cfeedb4082b71cc7d6879804fe667dc) by Grega Vrbančič).
- fix dependency issue for matplotlib on python 2.7.* ([6914538](https://github.com/NiaOrg/NiaPy/commit/6914538bf60b874129707d34988fcf7234d82263) by Grega Vrbančič).
- fix dependency issue with matplotlib ([7329cf9](https://github.com/NiaOrg/NiaPy/commit/7329cf9d2e9c6b014608ae9ad922caadbaa8f6a1) by Grega Vrbančič).
- fix dependencies versions. version bump to 2.0.0rc4 ([9e12d63](https://github.com/NiaOrg/NiaPy/commit/9e12d632a32b24c24652627d65a141f956050e2f) by Grega Vrbančič).
- fix travis.yml ([7f8f35e](https://github.com/NiaOrg/NiaPy/commit/7f8f35efcc0c376880bd443eae1f7106ae53ab0d) by Grega Vrbančič).
- fix travis config for python 3.7 ([0d92488](https://github.com/NiaOrg/NiaPy/commit/0d92488ced9b6eada3e6408ed54c955d200f7c82) by Grega Vrbančič).
- fix meta.yaml to build generic  anaconda package ([953432e](https://github.com/NiaOrg/NiaPy/commit/953432e078d7714be663f8b06d680ccecd776493) by Grega Vrbančič).
- fixes recipe. add envs for ci tests. etc ([b165b73](https://github.com/NiaOrg/NiaPy/commit/b165b73c906cf19abceef94ca458848f23d12e6b) by Grega Vrbančič).
- Fixes for return when stopping criteria when searching for maxima of problem ([1344f58](https://github.com/NiaOrg/NiaPy/commit/1344f58764785f0d19dac9c0e82117badc57482b) by Klemen).
- Fixed issue where worse conditions are accepted. ([c82f43e](https://github.com/NiaOrg/NiaPy/commit/c82f43ea53c49ea916c5d27373d5d02b4f3e32ca) by kivanc guckiran).
- Fix for random number ([8c430c9](https://github.com/NiaOrg/NiaPy/commit/8c430c97a1b91a2a06c544d6a1ad22dfde8ce0e2) by Klemen).
- Fixes for structure change ([a2f7a02](https://github.com/NiaOrg/NiaPy/commit/a2f7a026d6a7f83c2604ee20abb505ce40c0a0ca) by Klemen).
- Fixes for CMA-ES ([9a0052b](https://github.com/NiaOrg/NiaPy/commit/9a0052bf7751f4e39a2d7999372cdfc18263eb49) by Klemen).
- Fix for tabu search ([435fa44](https://github.com/NiaOrg/NiaPy/commit/435fa44f328514bcf31735f6aa0dc4f42eccffc0) by Klemen).
- Fix for simulated annealing algorithm ([8d29ca4](https://github.com/NiaOrg/NiaPy/commit/8d29ca495d977611b0fa60f2037c035676adf9ee) by Klemen).
- Fixed readme and added Tabu search algorithm ([fd030c7](https://github.com/NiaOrg/NiaPy/commit/fd030c7b153ef267222de3d76fd5cce303cae944) by Klemen).
- fix rtd conf ([63544aa](https://github.com/NiaOrg/NiaPy/commit/63544aa8e1bb6c097bcae0d26fa16d8861a8dfca) by GregaVrbancic).
- fix pipfile ([91e6100](https://github.com/NiaOrg/NiaPy/commit/91e6100dec6ada52b7ecd4d047b863cddba44678) by GregaVrbancic).
- fix codestyle ([69e1cea](https://github.com/NiaOrg/NiaPy/commit/69e1ceaeb22dd3fc781f547e199b51943688717d) by GregaVrbancic).
- fix documentation comments to render properly in algorithms package ([bb846c4](https://github.com/NiaOrg/NiaPy/commit/bb846c41d4b103cae5c09b26375c307de074af1d) by GregaVrbancic).
- fixed formating of benchmark comments to properrly render documentation. ([bfc20d1](https://github.com/NiaOrg/NiaPy/commit/bfc20d177cf1a340de935eddb286ea02527548e4) by GregaVrbancic).
- fix dependencies listing in docs ([0883374](https://github.com/NiaOrg/NiaPy/commit/08833745ef1b63d6ff0040496d8a858a2a745863) by GregaVrbancic).
- Fix for dynFWA and added new dynFWA-G algorithm ([4945793](https://github.com/NiaOrg/NiaPy/commit/494579346032d0c2e74105770e87a053d730d056) by Klemen).
- Fixes for Gravitational search algorithm ([6425225](https://github.com/NiaOrg/NiaPy/commit/64252257b130a810f83682a53fd17b9a7972d338) by Klemen).
- Fix for ES(1+ 1) and moved new implementation of jDE ([50c64d0](https://github.com/NiaOrg/NiaPy/commit/50c64d0dd43ac4b5fdb5fdf6a80204f17a9d6a25) by Klemen).
- Fix of NMM algorithm ([4be9921](https://github.com/NiaOrg/NiaPy/commit/4be9921b62685472263ee70019bbf802001c49ed) by Klemen).
- Fix KH ([ec9e0d4](https://github.com/NiaOrg/NiaPy/commit/ec9e0d42e02c298016654beea5e2e96588bfdfb1) by Klemen).
- Fixes for KH algorithm ([13138b9](https://github.com/NiaOrg/NiaPy/commit/13138b9944fa992fb16645087cfc08f667032b4e) by Klemen).
- Fixed problem type usage in code ([5950feb](https://github.com/NiaOrg/NiaPy/commit/5950feb4b10a5a6d4f5ed5912f5cca3cc28d7014) by Klemen).
- Fixes for ES algorithms ([a0a377b](https://github.com/NiaOrg/NiaPy/commit/a0a377b7f586dd82a25525387347b661497e6330) by Klemen).
- Fixed problem in SCA algorithm, added beter solution fixing method ([ce83ad3](https://github.com/NiaOrg/NiaPy/commit/ce83ad30de6d81647c9e672ab95a91d7f9ff6c81) by Klemen).
- Fixes for GA algorithm. ([4b1229b](https://github.com/NiaOrg/NiaPy/commit/4b1229b23c542aa4c734cdead502305d8f3a05d7) by Klemen).
- Fix updating current position for particles in MKE algorithm ([32edd7e](https://github.com/NiaOrg/NiaPy/commit/32edd7e38849d4fa8083a7839108e27418d0efeb) by Klemen).
- Fixed DE algorithm and full implementation of mutational strategys ([1fddef9](https://github.com/NiaOrg/NiaPy/commit/1fddef95a7fb60dd1187afd60f51a7e82d38a6be) by Klemen).
- Fixes for pylint tests ([8550edd](https://github.com/NiaOrg/NiaPy/commit/8550edd764190086dd4934e2d2650bb7df5fa712) by Klemen).
- Fixes for pycodestyle ([c08c5b0](https://github.com/NiaOrg/NiaPy/commit/c08c5b019f4413bf4c5155e1620b78b8ca9ac8ce) by Klemen).
- fix failing build ([a20a84f](https://github.com/NiaOrg/NiaPy/commit/a20a84f0cba5d64df1f57d6bb88d828cdd0e827e) by GregaVrbancic).
- Fixed DE evaluations counter ([2ee5a31](https://github.com/NiaOrg/NiaPy/commit/2ee5a31a73d4a78b7386bbb1d3d35cc17cdf0a53) by Uroš Mlakar).
- Fix renamed PyPI package ([9eab232](https://github.com/NiaOrg/NiaPy/commit/9eab232f64bd2f0337ba874e9bb382db0b51cb8a) by Jace Browning).

### Changed

- Changed package name to lowercase ([3bb1286](https://github.com/NiaOrg/NiaPy/commit/3bb12864f5e68b4a7d202ce58ca9e228216e7a90) by zStupan).
- changed source of random generation, tests added ([0a23957](https://github.com/NiaOrg/NiaPy/commit/0a239575225a5b35c8e68e491f84840b84efe952) by Luka Pečnik).
- Changed usage of print to logger printing ([8f86c41](https://github.com/NiaOrg/NiaPy/commit/8f86c41b99421f5cb4aefc1d8c8e2d2f3301c888) by Klemen).

### Removed

- Removed vim comment ([f64ad78](https://github.com/NiaOrg/NiaPy/commit/f64ad78582d2d5550610a10a98ba224a3c11f32e) by zStupan).
- Removed Infinity function (duplicate of Csendes) ([94cca09](https://github.com/NiaOrg/NiaPy/commit/94cca093aa2b3e93be815b070d86aa8c38c49d6d) by zStupan).
- remove export directory (#327) ([cc77c26](https://github.com/NiaOrg/NiaPy/commit/cc77c26661e25a1c798c506183f6bfe36f7ad7c6) by zStupan).
- Remove ThrowingTask and CountingTask (#323) ([d396b0e](https://github.com/NiaOrg/NiaPy/commit/d396b0e39da97d7e9b80a3021abdb075cf92ee26) by zStupan).
- Removed algohm and benchmark utility classes. ([fedfd5f](https://github.com/NiaOrg/NiaPy/commit/fedfd5f94a029593d7ae78430e8c3bb2d757631b) by zStupan).
- removed type_parameters method, fixed examples. ([5c94493](https://github.com/NiaOrg/NiaPy/commit/5c9449325069ec9abdc667e5dc1a2c752644852a) by zStupan).
- removed statistics utility ([aaddf8d](https://github.com/NiaOrg/NiaPy/commit/aaddf8d4746805233d4b7131306e1eb8f156cfa4) by zStupan).
- removed __future__ imports ([3e67c4f](https://github.com/NiaOrg/NiaPy/commit/3e67c4f80e4ac8e3dee7a66c0100a605d21a51c9) by zStupan).
- removed duplicated tests ([3d068e3](https://github.com/NiaOrg/NiaPy/commit/3d068e33bba6a5b0ba7276e18bbc39b634e7776e) by zStupan).
- Removed scipy dependency ([333928a](https://github.com/NiaOrg/NiaPy/commit/333928abfbe522ef2f9dcbd279763bac89ebd95c) by zStupan).
- Removed unnecessary index reset in runIteration ([e5454c4](https://github.com/NiaOrg/NiaPy/commit/e5454c41dc3b01e6e610b8d94b42bbe16d6351ce) by zStupan).
- Remove PyLint and cleanup ([4fe4945](https://github.com/NiaOrg/NiaPy/commit/4fe4945debd4aea37419fe5b5413804569844381) by Grega Vrbančič).
- Remove pylint dependency from Pipfile ([107844b](https://github.com/NiaOrg/NiaPy/commit/107844b44ae6a16bbf63ed964f675059c392e5f2) by Grega Vrbančič).
- remove python 3.8 target, due to incompatibility issues with scipy and numpy libraries. ([4e5adca](https://github.com/NiaOrg/NiaPy/commit/4e5adca1b17da223968348ee3ddfc3689fe9f97a) by Grega Vrbančič).
- remove class which is not algorithm from list. ([bf6d5cd](https://github.com/NiaOrg/NiaPy/commit/bf6d5cdd5a2c204382194440a53fe1d9cd4b0e22) by Grega Vrbančič).
- Removed old files ([8c7636e](https://github.com/NiaOrg/NiaPy/commit/8c7636ea598a70c49bd17f9e434b30852b93b311) by KlemenLapTop).
- Remove unused algorithms from main files ([f9f576d](https://github.com/NiaOrg/NiaPy/commit/f9f576ddcd70d8c00e108ce7144dbd7121edb04a) by KlemenLapTop).
- Removed some bolted code ([f9968a7](https://github.com/NiaOrg/NiaPy/commit/f9968a7177a4b51a6d71c4e8a1a9cae33e4eb196) by KlemenLapTop).
- remove 3.7 env because of unsupported some dev dependencies ([061de34](https://github.com/NiaOrg/NiaPy/commit/061de340f6ce0ede0a5c62a701f928aadba632c5) by Grega Vrbančič).
- Removed newer verison of Python ([8a83382](https://github.com/NiaOrg/NiaPy/commit/8a83382be9a17b75c66e5f4f20b3699cd20fd596) by Klemen).
- Removed build files for cec competions ([f3f82df](https://github.com/NiaOrg/NiaPy/commit/f3f82df4e4f8def79a5c2ceb48ec0869aa7efb62) by Klemen).

## [1.0.1](https://github.com/NiaOrg/NiaPy/releases/tag/1.0.1) - 2018-03-21

<small>[Compare with 1.0.0](https://github.com/NiaOrg/NiaPy/compare/1.0.0...1.0.1)</small>

### Added

- add dependencies list to README with link to development dependencies list. ([35046d3](https://github.com/NiaOrg/NiaPy/commit/35046d37cff92e213c08e6bc678a0eb2e5246792) by GregaVrbancic).

### Fixed

- fix ([20148a9](https://github.com/NiaOrg/NiaPy/commit/20148a97f43ddbf3958af59d0d35547e749cf51e) by lucijabrezocnik).
- fix paper title ([3fdd630](https://github.com/NiaOrg/NiaPy/commit/3fdd630d6d3a41936a4f0ff3a68f53d6619d5b2c) by GregaVrbancic).
- fix paper styling ([8e8df85](https://github.com/NiaOrg/NiaPy/commit/8e8df85c42955fe2ed467fc302ee6c864c73fc25) by GregaVrbancic).

## [1.0.0](https://github.com/NiaOrg/NiaPy/releases/tag/1.0.0) - 2018-02-28

<small>[Compare with first commit](https://github.com/NiaOrg/NiaPy/compare/cd5a1ff3e1c9f426fde8b40a625abc654c5434c2...1.0.0)</small>

### Added

- add scripts for running all examples ([8de916b](https://github.com/NiaOrg/NiaPy/commit/8de916bfaa2591945233b48d05886eca0938fb06) by GregaVrbancic).
- add getting started guide ([df35aed](https://github.com/NiaOrg/NiaPy/commit/df35aed68a9d811f813749acee810fb2b60cd87b) by Grega Vrbančič).
- added test for PSO ([5a38f5e](https://github.com/NiaOrg/NiaPy/commit/5a38f5e490783581193ddc62d087811c4fe800b1) by firefly-cpp).
- add testing section to documentation ([c7e87bb](https://github.com/NiaOrg/NiaPy/commit/c7e87bba5b7fd8bd0765a02e1f403f870b55b74f) by GregaVrbancic).
- add documentation for support ([7d3542d](https://github.com/NiaOrg/NiaPy/commit/7d3542d7596a154ecc027046ab29c98384599756) by GregaVrbancic).
- add NiaPy logo to index ([20d09c3](https://github.com/NiaOrg/NiaPy/commit/20d09c3b0e299966b6710a9119621c5f1e752e32) by GregaVrbancic).
- adding documentation ([ae0285a](https://github.com/NiaOrg/NiaPy/commit/ae0285aba97c692fdf571bd722d678e95d888a1a) by GregaVrbancic).
- add full sphinx documentation structure. ([4a3495a](https://github.com/NiaOrg/NiaPy/commit/4a3495a791657a739170e3c965b8e31ff4e0ba7f) by GregaVrbancic).
- add basic class documentation for algorithms ([3878ff1](https://github.com/NiaOrg/NiaPy/commit/3878ff1db474b534df3b122f9c7eea497a98ca02) by GregaVrbancic).
- add .readthedocs.yml ([3351859](https://github.com/NiaOrg/NiaPy/commit/3351859e34b387a1abaa9fccf40df2790a7a0cc6) by GregaVrbancic).
- add basic documentation structure ([91ea6c9](https://github.com/NiaOrg/NiaPy/commit/91ea6c9ee5e920281caeefbbb14916ab85d22b10) by GregaVrbancic).
- add basic documentation using Sphinx ([a553637](https://github.com/NiaOrg/NiaPy/commit/a553637fde03e0611f2d8715c28205ac241bd9f6) by GregaVrbancic).
- add MinGW guide ([a25c743](https://github.com/NiaOrg/NiaPy/commit/a25c74329b20878f971ea2f7a3f85461a144f1a0) by GregaVrbancic).
- add os compatibillity fixes. ([600abd6](https://github.com/NiaOrg/NiaPy/commit/600abd6923629d09afe5cd6abf059ba593206e9e) by GregaVrbancic).
- add some mingw installation guide text ([14f24ac](https://github.com/NiaOrg/NiaPy/commit/14f24ac606316593331d9efc5a6b15aa95c3ec14) by GregaVrbancic).
- add beginning of begginers guide. ([b9bb231](https://github.com/NiaOrg/NiaPy/commit/b9bb23186edcaab2244c911fbd3ff5bbaf541219) by Grega Vrbančič).
- Add ABC example to README.md ([44f58f0](https://github.com/NiaOrg/NiaPy/commit/44f58f047cfc252359f4813b74f7d53de0211602) by Grega Vrbančič).
- add basic latex export ([3ed416a](https://github.com/NiaOrg/NiaPy/commit/3ed416a695636a64b51dfa75638219415f835dc6) by GregaVrbancic).
- add comment of arguments for fpa.py ([cb973fb](https://github.com/NiaOrg/NiaPy/commit/cb973fb908dd42981b1715ada3014430d424a132) by rhododendrom).
- add tabulate dependency. ([d34352e](https://github.com/NiaOrg/NiaPy/commit/d34352eab56f4ad1a1bb69d2637673153d668dc7) by GregaVrbancic).
- add runner export to xlsx ([ad347e9](https://github.com/NiaOrg/NiaPy/commit/ad347e9443746845bbf12c0c53d63eea4228b50e) by GregaVrbancic).
- add runner fixes. add runner export to json ([43a8f00](https://github.com/NiaOrg/NiaPy/commit/43a8f0082c20439077cf4413a334156f017177b1) by GregaVrbancic).
- add abc to runner ([b1157c1](https://github.com/NiaOrg/NiaPy/commit/b1157c1943a1ed6077a04d8c8a32bce1bdfc9f55) by GregaVrbancic).
- add entries in README.md ([1ad4bd0](https://github.com/NiaOrg/NiaPy/commit/1ad4bd013d16659a157fa31c61931ec92012be3b) by GregaVrbancic).
- add schwefel variation implementations. ([2e9ff89](https://github.com/NiaOrg/NiaPy/commit/2e9ff89b1af22af2bf72eb492385878a7b2e357f) by GregaVrbancic).
- add whitley function implementation ([8d05b28](https://github.com/NiaOrg/NiaPy/commit/8d05b28a69029f7c377dbd5e42e6edbca30cdf3f) by GregaVrbancic).
- add contributors list to README.md ([7b2c59a](https://github.com/NiaOrg/NiaPy/commit/7b2c59a373c5b67539bfdc36cc58ae686c259b1f) by Grega Vrbančič).
- Added jDE,PSO,ABC,GA(buggy code) ([0f1e3a6](https://github.com/NiaOrg/NiaPy/commit/0f1e3a690153c12d696b3a35e7db4a15c067981d) by Uroš Mlakar).
- add support for all algorithms in Runner. add example usage with test. ([95ce127](https://github.com/NiaOrg/NiaPy/commit/95ce127f5ec54a7c9570f4cc146cf5be4a01b5af) by GregaVrbancic).
- add support for custom benchmark in runner. ([8f058c6](https://github.com/NiaOrg/NiaPy/commit/8f058c6020c07fa68bbfe170d2583913713f9d23) by GregaVrbancic).
- add support for DE algorithm ([791eb24](https://github.com/NiaOrg/NiaPy/commit/791eb24699c5d6198be2cb5b5f1ff32a5f739ea4) by Grega Vrbančič).
- add basic structure for runner ([20e4f29](https://github.com/NiaOrg/NiaPy/commit/20e4f291aed300984ed92cb73f93a30a4a422fb8) by GregaVrbancic).
- add modified algorithm implementation  (#17) ([b39ade5](https://github.com/NiaOrg/NiaPy/commit/b39ade59922e77897ae703afed09f1248dd3aba8) by Grega Vrbančič).
- add fpa example. update README.md with example. ([f9c33ec](https://github.com/NiaOrg/NiaPy/commit/f9c33ec320a4acac1f8991d123fd97a438b95995) by GregaVrbancic).
- add benchmarks module ([9d22ae6](https://github.com/NiaOrg/NiaPy/commit/9d22ae63c566893585aea6e3f0a64116ef1ffada) by GregaVrbancic). 	modified: NiaPy/__init__.py, 	new file: NiaPy/benchmarks/__init__.py, 	modified: NiaPy/benchmarks/rastrigin.py, 	modified: NiaPy/benchmarks/rosenbrock.py, 	modified: NiaPy/benchmarks/sphere.py
- add missing test file ([9a9c510](https://github.com/NiaOrg/NiaPy/commit/9a9c510295d459ee7e5dd0bfe4f757d4f4ace282) by GregaVrbancic).
- add simple test ([d241db1](https://github.com/NiaOrg/NiaPy/commit/d241db16e7848186387a86755b30da1b855ee6a8) by GregaVrbancic).
- add PR and issue templates. add some documentation ([f528731](https://github.com/NiaOrg/NiaPy/commit/f528731fa3a227485df1dddce0c4710d42ad8ca3) by Grega Vrbančič).
- added reference for DE ([dfab1a6](https://github.com/NiaOrg/NiaPy/commit/dfab1a634ab8b9ecc9ab3e26c802bdd34d6b2c50) by firefly-cpp).
- add needed dependencies (#7) ([8c5564c](https://github.com/NiaOrg/NiaPy/commit/8c5564c11c9affd9e8f025cb3b4f909a1c839331) by Grega Vrbančič).
- adding flower pollination algorithm ([0fec37f](https://github.com/NiaOrg/NiaPy/commit/0fec37f9483f0bf0a4fab625356ad3a41028c685) by rhododendrom).
- add hybrid bat algorithm implementation with example ([2c86e04](https://github.com/NiaOrg/NiaPy/commit/2c86e043717e01bac591d435b8cf6f02fd40ecb9) by GregaVrbancic).
- add content to README.md ([6c153a8](https://github.com/NiaOrg/NiaPy/commit/6c153a849b16a1063dd8385b35f036467757f888) by GregaVrbancic).
- add 2.7.14 python environment to .travis.yml ([abbcb45](https://github.com/NiaOrg/NiaPy/commit/abbcb45474024700e7a90d33ebc35d07e5be7f94) by GregaVrbancic).
- add featuring algorithms in README.md ([56b3891](https://github.com/NiaOrg/NiaPy/commit/56b3891821b33f241bc88b2d599afa7be92336fa) by GregaVrbancic).
- add disclaimer to README.md ([893a1b9](https://github.com/NiaOrg/NiaPy/commit/893a1b93348586cd9719d3152856205e2e8f9c0d) by GregaVrbancic).

### Fixed

- fix algorithms docs ([d885664](https://github.com/NiaOrg/NiaPy/commit/d885664e3ac1a31cf63263a7b16962a1d17c9aab) by GregaVrbancic).
- fix README.rst ([667b018](https://github.com/NiaOrg/NiaPy/commit/667b018199683058136f6f4e67e4932ac7413f46) by GregaVrbancic).
- fix cs code style ([a145abf](https://github.com/NiaOrg/NiaPy/commit/a145abfd82d9548aedaf0b71c1d594b16d2b0e79) by Grega Vrbančič).
- fixes PyPI project description style ([1fb9b90](https://github.com/NiaOrg/NiaPy/commit/1fb9b9033dccc0bb72e7672455c0c2da6545119b) by GregaVrbancic).
- fixes image issue in PyPI project description ([bf90995](https://github.com/NiaOrg/NiaPy/commit/bf90995232af990e920a2ba2009594a4fc5da787) by GregaVrbancic).
- fixes build scripts. version bump. ([8dda8e5](https://github.com/NiaOrg/NiaPy/commit/8dda8e5cc8c9a44bb0ec7ea51028d3f1a9008a7b) by GregaVrbancic).
- fixes PyPI project description. version bump. ([f0c7b5c](https://github.com/NiaOrg/NiaPy/commit/f0c7b5c1bac6743e5e03c676286980af931bd3af) by GregaVrbancic).
- fix ([8bdee89](https://github.com/NiaOrg/NiaPy/commit/8bdee890fcd529c64c33839c1836db94d0eb3803) by Lucija Brezočnik).
- fix code for python versions compatibillity ([94d605f](https://github.com/NiaOrg/NiaPy/commit/94d605fe14da9cd9b471ca5bb86d78aec5e8ed6c) by GregaVrbancic).
- fix call method ([219d691](https://github.com/NiaOrg/NiaPy/commit/219d691d337c1dadc7cd4daea0a8e1bbf45b2fb3) by GregaVrbancic).
- fix code style issues ([44eeb0b](https://github.com/NiaOrg/NiaPy/commit/44eeb0b3f6113e876da0e5d67f623a6dd0c8b6a0) by GregaVrbancic).
- fix build ([f8dab84](https://github.com/NiaOrg/NiaPy/commit/f8dab84a9a84c6bb5a9315ca07c3052edee53309) by Lucija Brezočnik).
- fix docs ([e9c4c60](https://github.com/NiaOrg/NiaPy/commit/e9c4c608bb4fc7bea49524da84004a5d16d7a929) by Grega Vrbančič).
- fixes on jDE ([ef5dfcf](https://github.com/NiaOrg/NiaPy/commit/ef5dfcf6607b61602cf6ca2a25b61c4a3fdd1342) by firefly-cpp).
- fixes ([f4b2673](https://github.com/NiaOrg/NiaPy/commit/f4b2673a60f2076ebb012fefc02c480fb98a3c4f) by Grega Vrbančič).
- fix code style ([06d7c71](https://github.com/NiaOrg/NiaPy/commit/06d7c7189b6e952dd4fe37cc8e3d785ced2013c0) by Grega Vrbančič).
- Fixed some problems in CS ([062855b](https://github.com/NiaOrg/NiaPy/commit/062855ba0473cfb9e08f1d587ad8f4edec04c2c9) by rhododendrom).
- fix auto build docs ([ecf9a4e](https://github.com/NiaOrg/NiaPy/commit/ecf9a4e347ddad8d7f306c84d6b400db4b22a397) by GregaVrbancic).
- fix docs build ([97359ea](https://github.com/NiaOrg/NiaPy/commit/97359ea27e18938f6358563d26acf0db55ad52ec) by GregaVrbancic).
- fix indent ([b56c412](https://github.com/NiaOrg/NiaPy/commit/b56c412700b9e741a02ff3fa62a68edde3eae9be) by lucijabrezocnik).
- fix codestyle ([b3bc7ab](https://github.com/NiaOrg/NiaPy/commit/b3bc7abee38f744daaccce48d007c3f610081de0) by Grega Vrbančič).
- fixing codestyle ([6f7de3b](https://github.com/NiaOrg/NiaPy/commit/6f7de3b203607fa2ae4bccea50fa80c066c925dc) by Grega Vrbančič).
- Fixed evals, added cuckoo search ([372ddbe](https://github.com/NiaOrg/NiaPy/commit/372ddbe8998b3fc18439688ae860308410ee92e2) by Uroš Mlakar).
- fix issues ([dbf2c1f](https://github.com/NiaOrg/NiaPy/commit/dbf2c1f9b76aa6193cdabe4dac93ba191218d5b1) by Lucija Brezočnik).
- fix setup.py ([a86d191](https://github.com/NiaOrg/NiaPy/commit/a86d191198cb9cf3dbc78218278ae0e1e64f3339) by GregaVrbancic).
- fix division by 0 ([0e9e112](https://github.com/NiaOrg/NiaPy/commit/0e9e1124a72e36f0b6aaf5114da137e9e619eba6) by GregaVrbancic).
- fix latex export ([6f8895d](https://github.com/NiaOrg/NiaPy/commit/6f8895ddc3a5ba8c53a51ba2c83080fe1f6f9af6) by GregaVrbancic).
- fix code style of function tests ([d37a920](https://github.com/NiaOrg/NiaPy/commit/d37a920283b8310dcfc32550941d76718cf25192) by GregaVrbancic).
- fixed ([d27d2c8](https://github.com/NiaOrg/NiaPy/commit/d27d2c8aafd9b42bcc76b00cbde850de2d318ab9) by lucijabrezocnik).
- fix code style syntax ([613bd03](https://github.com/NiaOrg/NiaPy/commit/613bd03ac1275f09cb4f9e1888929f5296a20a45) by Grega Vrbančič).
- fix merge ([1253298](https://github.com/NiaOrg/NiaPy/commit/1253298405498701c0468dac60e2cd06542a9a2a) by GregaVrbancic).
- fix code style and comment ([116ff3a](https://github.com/NiaOrg/NiaPy/commit/116ff3a7c8e0bba50e1bb12b01681208e79b0247) by GregaVrbancic).
- fix bounds for sphere function ([d669d11](https://github.com/NiaOrg/NiaPy/commit/d669d11ab9904b576251e5a9a2a47c0bc8e10b93) by GregaVrbancic).
- fix issues with benchmarks. ([58badd2](https://github.com/NiaOrg/NiaPy/commit/58badd2ad4c5565751339a9118aba04a1826ee0e) by GregaVrbancic).
- fix logger ([f6ac839](https://github.com/NiaOrg/NiaPy/commit/f6ac839ffdd6fc2ff31148d0dcbf28916f335c64) by GregaVrbancic).
- fix old class notation ([a1bc347](https://github.com/NiaOrg/NiaPy/commit/a1bc347752dae41222da5dff3c9958348bc39354) by GregaVrbancic).
- fix test code style ([4a4df88](https://github.com/NiaOrg/NiaPy/commit/4a4df88bbea889b066e02a6704d46e64945d7886) by GregaVrbancic).
- fixing indentation ([c80aa38](https://github.com/NiaOrg/NiaPy/commit/c80aa38fd3aa8bd4988867c3af8c0d84a170cae5) by firefly-cpp).

### Changed

- changes ([951a224](https://github.com/NiaOrg/NiaPy/commit/951a224aad100fbfb1c3b9f44a7c7b7348ab7df6) by firefly-cpp).
- changes in PSO ([e3f0066](https://github.com/NiaOrg/NiaPy/commit/e3f00661facb32f0c08fd17ea5e450dea62d80c9) by firefly-cpp).
- changes in DE & jDE ([b579a8a](https://github.com/NiaOrg/NiaPy/commit/b579a8ab418001d5360d086cf0e5d99dc9eef745) by rhododendrom).
- changes in CS ([30cd1af](https://github.com/NiaOrg/NiaPy/commit/30cd1aff1ee688c3f217abb232f8bc428dd158d1) by rhododendrom).
- changes in README ([df761d8](https://github.com/NiaOrg/NiaPy/commit/df761d8d57392357f58b3fa1ca84278de12a1a13) by firefly-cpp).
- changes in FA, HBA ([f6685cf](https://github.com/NiaOrg/NiaPy/commit/f6685cfd903c94d5ca7fe5314a45c66d74c6b84c) by firefly-cpp).
- changed FPA ([6c9f445](https://github.com/NiaOrg/NiaPy/commit/6c9f4458bb2b69270aca552a887c6b46e351a863) by firefly-cpp).
- changed gwo ([246d84e](https://github.com/NiaOrg/NiaPy/commit/246d84e01b268c6188cbcb36d38ce23918efd8f5) by firefly-cpp).

### Removed

- remove print ([ab9582f](https://github.com/NiaOrg/NiaPy/commit/ab9582fcab234d9e0e173ce1ea229880d1fdb618) by firefly-cpp).
- remove tabulate dependency ([9ed388b](https://github.com/NiaOrg/NiaPy/commit/9ed388b82ff17da0646997c5983fa2cbe3864fd0) by GregaVrbancic).

## [2.7.0](https://github.com/NiaOrg/NiaPy/releases/tag/2.7.0) - 2026-02-06

<small>[Compare with v2.6.1](https://github.com/NiaOrg/NiaPy/compare/v2.6.1...2.7.0)</small>

### Added

- Add tests, example, and algorithm documentation for MShOA ([d5968ef](https://github.com/NiaOrg/NiaPy/commit/d5968ef239a6b556c8c15a0bc67deb8fa098af1e) by gunbaz).

### Fixed

- Fix Codacy style issues for MShOA ([812e420](https://github.com/NiaOrg/NiaPy/commit/812e420b1bd242022769fe23465cc477e2be099a) by gunbaz).

### Removed

- Remove executable perms from examples/run_all.sh ([ae83472](https://github.com/NiaOrg/NiaPy/commit/ae83472e07db5af7d15c0873c9b8bc4fb7423ca8) by Benjamin A. Beasley).
- Remove trailing whitespace in MShOA ([08a7e84](https://github.com/NiaOrg/NiaPy/commit/08a7e846a132877934f11e9c4b4f556fe746d0f0) by gunbaz).
- Remove blank line in test_run_iteration ([d21cdbe](https://github.com/NiaOrg/NiaPy/commit/d21cdbe5c508f4013a82ed55426aa9b58c069f85) by gunbaz).

## [v2.6.1](https://github.com/NiaOrg/NiaPy/releases/tag/v2.6.1) - 2025-11-24

<small>[Compare with v2.6.0](https://github.com/NiaOrg/NiaPy/compare/v2.6.0...v2.6.1)</small>

## [v2.6.0](https://github.com/NiaOrg/NiaPy/releases/tag/v2.6.0) - 2025-11-21

<small>[Compare with v2.5.2](https://github.com/NiaOrg/NiaPy/compare/v2.5.2...v2.6.0)</small>

### Fixed

- fix: dependecies and conda build (#720) ([2f86304](https://github.com/NiaOrg/NiaPy/commit/2f86304188d1ce8b4f511f65949711a82ab2bf97) by Grega Vrbančič). Co-authored-by: Copilot <175728472+Copilot@users.noreply.github.com>, Co-authored-by: Copilot <198982749+Copilot@users.noreply.github.com>, Co-authored-by: GregaVrbancic <1894788+GregaVrbancic@users.noreply.github.com>

## [v2.5.2](https://github.com/NiaOrg/NiaPy/releases/tag/v2.5.2) - 2025-01-06

<small>[Compare with v2.5.1](https://github.com/NiaOrg/NiaPy/compare/v2.5.1...v2.5.2)</small>

### Fixed

- Fix ([54ef8df](https://github.com/NiaOrg/NiaPy/commit/54ef8df9166e8df9518ec4f0a3faca09a7d4ee86) by Grega Vrbančič).
- fix dependabot config ([109563f](https://github.com/NiaOrg/NiaPy/commit/109563f3b51ba16ff809ae9cffc2f7f2e8c1ded3) by Grega Vrbančič).
- Fix numpy 2.0 compatibility in ILSHADE implementation ([99cb246](https://github.com/NiaOrg/NiaPy/commit/99cb246ed483d5961d4ff17395732abcb85dced1) by Iztok Fister Jr.).

## [v2.5.1](https://github.com/NiaOrg/NiaPy/releases/tag/v2.5.1) - 2024-10-29

<small>[Compare with v2.3.1](https://github.com/NiaOrg/NiaPy/compare/v2.3.1...v2.5.1)</small>

### Added

- added run and test files ([362f5a9](https://github.com/NiaOrg/NiaPy/commit/362f5a933a149f76c1f9c421c44938f97c162e54) by Grega).

### Fixed

- fix: scout bee phrase of ABC ([81a4fd9](https://github.com/NiaOrg/NiaPy/commit/81a4fd92ea3834a0224835639aaf706eeb2340e0) by 陈薛强).
- fixed comma __init__.py ([2c6e4f2](https://github.com/NiaOrg/NiaPy/commit/2c6e4f29ef686102fedea8e4cc5e7039b2d0ced6) by GregaRubin).
- fixed numpy compatibility errors ([6ba82fa](https://github.com/NiaOrg/NiaPy/commit/6ba82fa28fb68644b2cee16976fd69d834709001) by zStupan).

## [v2.3.1](https://github.com/NiaOrg/NiaPy/releases/tag/v2.3.1) - 2024-05-17

<small>[Compare with v2.3.0](https://github.com/NiaOrg/NiaPy/compare/v2.3.0...v2.3.1)</small>

### Fixed

- fix: workflow for publishing to pypi ([9e61439](https://github.com/NiaOrg/NiaPy/commit/9e61439fb080b72deec22e8e96c7bd20772b981a) by Grega Vrbančič).

## [v2.3.0](https://github.com/NiaOrg/NiaPy/releases/tag/v2.3.0) - 2024-05-17

<small>[Compare with v2.2.0](https://github.com/NiaOrg/NiaPy/compare/v2.2.0...v2.3.0)</small>

## [v2.2.0](https://github.com/NiaOrg/NiaPy/releases/tag/v2.2.0) - 2024-05-17

<small>[Compare with 2.1.0](https://github.com/NiaOrg/NiaPy/compare/2.1.0...v2.2.0)</small>

### Added

- add example code ([de3a522](https://github.com/NiaOrg/NiaPy/commit/de3a5229dfd366634ab0321e6421ba9817519450) by zStupan).

### Removed

- Remove TestingTask class ([d783f69](https://github.com/NiaOrg/NiaPy/commit/d783f69f6049c9baa6dc79189c47e1ac16d96a75) by zStupan).

## [2.1.0](https://github.com/NiaOrg/NiaPy/releases/tag/2.1.0) - 2023-12-19

<small>[Compare with 2.0.5](https://github.com/NiaOrg/NiaPy/compare/2.0.5...2.1.0)</small>

### Added

- Add repology badge ([6d56ff5](https://github.com/NiaOrg/NiaPy/commit/6d56ff579d42c5a4960f7ff5e7d482628bdb3967) by Iztok Fister Jr).
- Added pyproject.toml and poetry lock ([f459f56](https://github.com/NiaOrg/NiaPy/commit/f459f56152fa8da1e027d125233f44931706bff0) by zStupan).
- added before_run and after_run callbacks. added a reference to the algorithm in Callback class ([f54f7c2](https://github.com/NiaOrg/NiaPy/commit/f54f7c2008a20eee90ce1447406bfd7e3fa9dcab) by zStupan).
- added callback example ([ea82514](https://github.com/NiaOrg/NiaPy/commit/ea82514dff8aa252652c7f7dd7ad059d91721c92) by zStupan).
- Added callbacks, removed the run_task and iteration_generator methods, moved functionallity to Algorithm.run ([cc08dac](https://github.com/NiaOrg/NiaPy/commit/cc08dac1163f96bb6ee2ed394a333ebe730b2582) by zStupan).

### Fixed

- fixed tests ([a9e68b4](https://github.com/NiaOrg/NiaPy/commit/a9e68b4f9f3926aaa5ee586c0fc69a0fc597bf90) by zStupan).
- fix pypi workflow ([5966cf3](https://github.com/NiaOrg/NiaPy/commit/5966cf330a89ec282008d0395cab47e4261b7e89) by zStupan).
- fix docs warnings ([ab71ddc](https://github.com/NiaOrg/NiaPy/commit/ab71ddcd5b840fdc4032eeec44d37f9be8be91c0) by zStupan).

### Removed

- removed unused files ([a48d1ff](https://github.com/NiaOrg/NiaPy/commit/a48d1ffd342aea27dbb1f81780acca7ed8fddce5) by zStupan).
- remove pytest-custom-exit-code plugin ([90a15ed](https://github.com/NiaOrg/NiaPy/commit/90a15ed1b9cb85c399616370d9f76f182ef59f43) by zStupan).

## [2.0.5](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.5) - 2023-03-26

<small>[Compare with 2.0.4](https://github.com/NiaOrg/NiaPy/compare/2.0.4...2.0.5)</small>

### Fixed

- fixed exporting to excel ([45d0e5f](https://github.com/NiaOrg/NiaPy/commit/45d0e5ff3f0d327b21d35704af49b76370bc5da2) by zStupan).

## [2.0.4](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.4) - 2022-11-20

<small>[Compare with 2.0.3](https://github.com/NiaOrg/NiaPy/compare/2.0.3...2.0.4)</small>

### Fixed

- Fix lint errors ([51d46b2](https://github.com/NiaOrg/NiaPy/commit/51d46b22dbda926b8d69e8dbfedd8f3099db1d44) by zStupan).

## [2.0.3](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.3) - 2022-09-03

<small>[Compare with 2.0.2](https://github.com/NiaOrg/NiaPy/compare/2.0.2...2.0.3)</small>

### Fixed

- Fix issue with verions ([8c2db3e](https://github.com/NiaOrg/NiaPy/commit/8c2db3edac1b853facc90f1eaffc41e21b45a64d) by Grega Vrbančič).
- fixes in lshade.py ([25704ba](https://github.com/NiaOrg/NiaPy/commit/25704bae949238ef41ad93513c830554b45381bd) by Ales).
- fixes in  shade.py ([e6e5a4a](https://github.com/NiaOrg/NiaPy/commit/e6e5a4a37af903e081e7598718e4923b94886b0b) by Ales).

## [2.0.2](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.2) - 2022-05-22

<small>[Compare with 2.0.1](https://github.com/NiaOrg/NiaPy/compare/2.0.1...2.0.2)</small>

### Added

- Added get_parameters to ParticleSwarmOptimization ([9a392f6](https://github.com/NiaOrg/NiaPy/commit/9a392f60431ffa8069bc981257e1178627fbf315) by zStupan).

### Fixed

- Fix get_parameters ([c8acca8](https://github.com/NiaOrg/NiaPy/commit/c8acca835654449c08240416bb04cc075f883a28) by zStupan).

## [2.0.1](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.1) - 2022-03-05

<small>[Compare with 2.0.0](https://github.com/NiaOrg/NiaPy/compare/2.0.0...2.0.1)</small>

### Added

- Add instructions for install from AUR ([e437349](https://github.com/NiaOrg/NiaPy/commit/e43734905f8c60356b5e824f9f2ae0eec15a73c6) by Carlos Aznarán Laos).
- Add nice badge for showing the total downloads of this package (#370) ([08f24ff](https://github.com/NiaOrg/NiaPy/commit/08f24ffc79fe324bc9c66ee7186ef98633026005) by firefly-cpp). Co-authored-by: Grega Vrbančič <grega.vrbancic@gmail.com>
- Add incremental testing to main workflow supported with cache (#369) ([652f482](https://github.com/NiaOrg/NiaPy/commit/652f482c1212d60ffa156eeadd712a5a7b20b9c9) by Grega Vrbančič).
- Add pytest-testmon to reduce the execution time of tests. (#366) ([906db6c](https://github.com/NiaOrg/NiaPy/commit/906db6cbd082ebb3b4ac8f96e969914fba1860da) by Grega Vrbančič).

### Fixed

- fix formatting ([5b2c174](https://github.com/NiaOrg/NiaPy/commit/5b2c174c5d8c085191be1cea4dbbac1547cc4f90) by zStupan).
- Fix example ([9f0d807](https://github.com/NiaOrg/NiaPy/commit/9f0d8070946d3799cb94343b7d7821536ba27aea) by zStupan).
- fix broken flake8 ([6433e0e](https://github.com/NiaOrg/NiaPy/commit/6433e0e00857c530cdccc1d3e6c99e5b4b47a360) by zStupan).
- Fix setup error ([6f26a93](https://github.com/NiaOrg/NiaPy/commit/6f26a93703162726a949db5e2997e7c5a2ad0b59) by zStupan).
- Fix bash configuration in main workflow ([4f9108c](https://github.com/NiaOrg/NiaPy/commit/4f9108cebca729a8dd6d60c9569be29ea0846b14) by Grega Vrbančič).
- fixed linter error ([fe545db](https://github.com/NiaOrg/NiaPy/commit/fe545db33a31465bdefd0f3103cca2ef5c43f645) by zStupan).
- fixed Alpine2 test ([1bc80de](https://github.com/NiaOrg/NiaPy/commit/1bc80de124d7503d81f67c46ab55f54947a818c8) by zStupan).
- Fixed clonalg implementation ([d14257c](https://github.com/NiaOrg/NiaPy/commit/d14257ccb7868c7519ae72f8886d2e1722cc95e8) by zStupan).
- Fixed michalewicz references ([4e1324e](https://github.com/NiaOrg/NiaPy/commit/4e1324ed9988aa27999f5d8a86a29cb581a01981) by Francisco J. Solis).
- Fixed more typos in Python files ([5b38deb](https://github.com/NiaOrg/NiaPy/commit/5b38debe1f81788082153af59d2ce3a7c314eae4) by Francisco J. Solis).
- Fixed typos over comments on Python files ([3698516](https://github.com/NiaOrg/NiaPy/commit/3698516f1c46fc0e64e535ef5e87fce2f17e1351) by Francisco J. Solis).

## [2.0.0](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0) - 2021-12-27

<small>[Compare with 1.0.1](https://github.com/NiaOrg/NiaPy/compare/1.0.1...2.0.0)</small>

### Added

- Add badge for Fedora (#356) ([c707ed3](https://github.com/NiaOrg/NiaPy/commit/c707ed30a1f4011fd3e4d68f4e904022a8530d03) by firefly-cpp).
- Add test_loa.py ([393b495](https://github.com/NiaOrg/NiaPy/commit/393b49596aaca6ee56f179f31d82557feff45064) by AljoM).
- Added an algorithm ([8a323c0](https://github.com/NiaOrg/NiaPy/commit/8a323c0255ff302d599a8ff80833bfd15c80a985) by AljoM).
- Added run_loa.py ([8788848](https://github.com/NiaOrg/NiaPy/commit/8788848cea21e5bf0b84007fc993f812405d9a56) by AljoM).
- Added loa.py ([2d7f1d4](https://github.com/NiaOrg/NiaPy/commit/2d7f1d4d8dd15c778b3a7a2c02be3851a6c7d892) by AljoM).
- Added missing test problems. ([e7323ce](https://github.com/NiaOrg/NiaPy/commit/e7323ce952d3a67059014f4e78796016c43ed0c9) by zStupan).
- Added CLONALG. ([95df86c](https://github.com/NiaOrg/NiaPy/commit/95df86c51d37dbb9401cfa420bdf6800d42b34e8) by zStupan).
- Add Python 3.10 tag (#336) ([ae8e112](https://github.com/NiaOrg/NiaPy/commit/ae8e1128bfe07034d6cf6f2c930a9f6e7d2443bc) by firefly-cpp).
- added Problems.md ([bf7a5df](https://github.com/NiaOrg/NiaPy/commit/bf7a5df3f5727c4eaaa95c68bf7161953ef7a229) by zStupan).
- added feature selection tutorial ([57965bf](https://github.com/NiaOrg/NiaPy/commit/57965bfcf6143fa28b09ff73e7613a1ab079995a) by zStupan).
- added missing algorithms to factory ([9306a5c](https://github.com/NiaOrg/NiaPy/commit/9306a5c456ee9006780cdae3be95b32a342b8ed8) by zStupan).
- Added flag to enable/disable swarming ([a6bdd5e](https://github.com/NiaOrg/NiaPy/commit/a6bdd5e4f3d2a7deec6042aff92dd2685f05f264) by zStupan).
- Added factory util functions. ([0a401cc](https://github.com/NiaOrg/NiaPy/commit/0a401ccb25bda64b09a398a969da66f15aaea6d5) by zStupan).
- added a more robust backwards compatible check for main thread ([4bcd79f](https://github.com/NiaOrg/NiaPy/commit/4bcd79f14edfe1eb4adc9bd3f7ed5b89554e62bf) by zStupan).
- Added BFOA example ([fed0b20](https://github.com/NiaOrg/NiaPy/commit/fed0b204a2244af86732ec18e56257ce40aea095) by zStupan).
- Added BFOA implementation ([0b5b6a8](https://github.com/NiaOrg/NiaPy/commit/0b5b6a8c18b711284d47668f5c5311213811eb02) by zStupan).
- Added mean skipping NaNs and infs ([ca02a4d](https://github.com/NiaOrg/NiaPy/commit/ca02a4dd70ae99d027695ba1069c133a95297c0b) by Francisco J. Solis-Munoz).
- Add workflow for publish to anaconda, setup.py fixes (#259) ([16532a5](https://github.com/NiaOrg/NiaPy/commit/16532a5ef66356b043ac8731e5d666e8aaf43f76) by Grega Vrbančič).
- Add python 3.8 (#250) ([1526826](https://github.com/NiaOrg/NiaPy/commit/15268263e2709a71df970c9529a3eeb2d6a78498) by Grega Vrbančič).
- Added fixes for BA algorithms. ([26e8367](https://github.com/NiaOrg/NiaPy/commit/26e83675a2ec4ee36472fe5221886787348bfe96) by Klemen@Haxor).
- Added fixes for flake ([336aafe](https://github.com/NiaOrg/NiaPy/commit/336aafe6aedc562a8a513b60d7c0e99123ef3b0e) by Klemen@Haxor).
- Added some fixes to the examples ([3998385](https://github.com/NiaOrg/NiaPy/commit/399838510dca1f4a13d5d16e224a9cb7c01afb95) by Klemen@Haxor).
- Added some fixes for BA algorithms ([556c136](https://github.com/NiaOrg/NiaPy/commit/556c136d896b04095552147d890bc307d0bb4964) by Klemen@Haxor).
- Added fixed exampels ([7e9cafd](https://github.com/NiaOrg/NiaPy/commit/7e9cafdf32ce59bdb9045f6ca8c751be695eff5c) by Klemen Berkovic).
- Added some fixes for non ASCII ([9374895](https://github.com/NiaOrg/NiaPy/commit/9374895ba562a157550382c8da7a7d5171ec2dad) by Klemen@Haxor).
- Added new algorithms and test for them ([505d250](https://github.com/NiaOrg/NiaPy/commit/505d250376e16397a5278ea271db0d88bccefd2c) by Klemen@Haxor).
- Added some igneing for flake ([1eafb9f](https://github.com/NiaOrg/NiaPy/commit/1eafb9fc1a37d1edff00282bf5290b3cd0fffb05) by Klemen@Haxor).
- Added fixes for ploting method of convegence graph ([20460fe](https://github.com/NiaOrg/NiaPy/commit/20460fecb8d585dad388a1c63a1cf58c7c269b5d) by Klemen@Haxor).
- Added new tests for tasks and added fix for conv plot ([e92dd26](https://github.com/NiaOrg/NiaPy/commit/e92dd266466ab98666bed62cb1f1b41b40d0df85) by Klemen@Haxor).
- Added new fixes for tests. ([d6c518f](https://github.com/NiaOrg/NiaPy/commit/d6c518f49271bad73958c78d00677500de08267a) by Klemen@Haxor).
- Added fixes for tests ([3c8bb50](https://github.com/NiaOrg/NiaPy/commit/3c8bb50f76320bdde9659d328149e06fb665ab41) by Klemen@Haxor).
- Added some fixes for flake ([ef0a038](https://github.com/NiaOrg/NiaPy/commit/ef0a038b1851bbee7f86e459151079a4e616e0a8) by Klemen@Haxor).
- Added fixed runing problems based on docstrings ([cd6a10b](https://github.com/NiaOrg/NiaPy/commit/cd6a10b16bbe5eb3fd2b83728c1cfc08ca170472) by Klemen@Haxor).
- Added new fixes for tests ([2d52403](https://github.com/NiaOrg/NiaPy/commit/2d52403b81b3f108c591d2557a6a10d386c36b0a) by Klemen@Haxor).
- Added updated examples ([a9e46f9](https://github.com/NiaOrg/NiaPy/commit/a9e46f99dd4ce787da01deccba534701e8450458) by Klemen@Haxor).
- Added missing examples for the algorithms ([26af264](https://github.com/NiaOrg/NiaPy/commit/26af2643303455646f773c6c239dc5566f22394c) by Klemen@Haxor).
- Added fixes for SCA algorithm for new interface ([90f6f09](https://github.com/NiaOrg/NiaPy/commit/90f6f09959c25fc0ea3ad5ac1428f2b2d813d233) by Klemen@Haxor).
- Added fixes for MKE algorithm for new interface ([0e6423b](https://github.com/NiaOrg/NiaPy/commit/0e6423b5b3ecb737679ce268774332ad5f15c361) by Klemen@Haxor).
- Added fixes for MFO algorihm for new interface ([22f9a0a](https://github.com/NiaOrg/NiaPy/commit/22f9a0a5a975c1ccd4d1bc6c2ed2a0d4eee0a6ae) by Klemen@Haxor).
- Added fixes for MBO algoirhm for new interface ([56c18b2](https://github.com/NiaOrg/NiaPy/commit/56c18b2f4c99fd3e4368f898ff89390ba5aa6451) by Klemen@Haxor).
- Added fixes for KH algorithm for the new interface ([6003347](https://github.com/NiaOrg/NiaPy/commit/600334789838c741196e9b796a1dcf8ef632fd47) by Klemen@Haxor).
- Added fixes for HS algorithm for new interface ([9a17f44](https://github.com/NiaOrg/NiaPy/commit/9a17f447e0d39e6939a6cde42fbd075ab4f08c8c) by Klemen@Haxor).
- Added fixes for GWO algorithm for new interface ([d3e20e8](https://github.com/NiaOrg/NiaPy/commit/d3e20e8d738e3c40931e146bd6554c1f661ee950) by Klemen@Haxor).
- Added fixes for GSO algorithm for new interface ([4c22207](https://github.com/NiaOrg/NiaPy/commit/4c22207b1cdec0758db14ed6eb8939a89ee5dfb4) by Klemen@Haxor).
- Added fixes for GSA algorithm for new interface ([e14408b](https://github.com/NiaOrg/NiaPy/commit/e14408bdd5080f4fbd09a115038f0247ddd681ee) by Klemen@Haxor).
- Added fixes for GA algorithm for new interface ([6fc51bc](https://github.com/NiaOrg/NiaPy/commit/6fc51bcd84bf4db3b6102bf5578e88b71620260f) by Klemen@Haxor).
- Added fixes for FWA algorihtm for new interface ([de680bb](https://github.com/NiaOrg/NiaPy/commit/de680bb7a29f569703d3d938cda5856213546c21) by Klemen@Haxor).
- Added fixes for FSS algorithm for the new interface ([8310e9e](https://github.com/NiaOrg/NiaPy/commit/8310e9ed926c78f1f4e83f6011de49fcc767ad3f) by Klemen@Haxor).
- Added fixes for FPA algorithm for the new interface ([0cb319b](https://github.com/NiaOrg/NiaPy/commit/0cb319bd7f6bb296c9599d9372c6a84edf6bf6aa) by Klemen@Haxor).
- Added fixes for FOA algorithm for the new interface ([7fb43b1](https://github.com/NiaOrg/NiaPy/commit/7fb43b1abaf942d90783bd652e3d7c44babd4c8c) by Klemen@Haxor).
- Added fixes for FA algorithm for the new interface ([b8c79aa](https://github.com/NiaOrg/NiaPy/commit/b8c79aa671931b3d9235f31de28670b9eaa0a553) by Klemen@Haxor).
- Added fixes for ES algorithms for the new interface ([fbb51ac](https://github.com/NiaOrg/NiaPy/commit/fbb51acd2b3deaa8e0c40499b5d6c5e8a44ddba1) by Klemen@Haxor).
- Added fixes for DE algorithms for the new interface ([2800e0c](https://github.com/NiaOrg/NiaPy/commit/2800e0c4ddc220ef04671025538cd50ce1f0fd3b) by Klemen@Haxor).
- Added fixes for CSO algorihm for the new interface ([483283c](https://github.com/NiaOrg/NiaPy/commit/483283c427257cebe25911e0173277efa5895b19) by Klemen@Haxor).
- Added fixes for CS algorithm for the new interface ([b642ed2](https://github.com/NiaOrg/NiaPy/commit/b642ed25e7aaa5984a24030ec308774728c5382b) by Klemen@Haxor).
- Added fixes for CRO algorihtm for the new interface ([114f9a7](https://github.com/NiaOrg/NiaPy/commit/114f9a7f943102c661d64a851898ac055018aff6) by Klemen@Haxor).
- Added fixes for CA algorithm for the new interface ([1444601](https://github.com/NiaOrg/NiaPy/commit/1444601bc30e7616646175740975129fa570ea5d) by Klemen@Haxor).
- Added fixes for BEA algorithm for new interface ([3adc417](https://github.com/NiaOrg/NiaPy/commit/3adc417f313475f7eba697ea2309d36816472d22) by Klemen@Haxor).
- Added fixes for BA algorithm for new interface ([97e5a14](https://github.com/NiaOrg/NiaPy/commit/97e5a14b807f25329a52e9f37169bf313c03de3c) by Klemen@Haxor).
- Added fixes for PSO algorihm and added new PSO algorithms to the framework ([e83f545](https://github.com/NiaOrg/NiaPy/commit/e83f5451e58f59ab6b5c91ca135e951c7a20d86b) by Klemen@Haxor).
- Added pylint to the makefile ([416d91a](https://github.com/NiaOrg/NiaPy/commit/416d91a25197dee0f2e588798523a3b1b32db5fd) by Klemen@Haxor).
- Added documentation to the benchmarks ([fcafc4f](https://github.com/NiaOrg/NiaPy/commit/fcafc4f58f6398bee4c234434c7ceb3d84066d16) by Klemen@Haxor).
- Added documentation to benchmarks ([e5f534c](https://github.com/NiaOrg/NiaPy/commit/e5f534c079504227edd90fd011dc9512f6f2a18b) by Klemen@Haxor).
- Added some fixes for test functions ([0988707](https://github.com/NiaOrg/NiaPy/commit/0988707cc01dc45d2980c0bb80643f8c48fc84ee) by Klemen@Haxor).
- Added documentation to the ackley funciton ([f9b2830](https://github.com/NiaOrg/NiaPy/commit/f9b283079a57678bd09321fcd184c92c674f9de9) by Klemen@Haxor).
- Added some fixes for alpine function ([03cea49](https://github.com/NiaOrg/NiaPy/commit/03cea4938a7817ebbb6536e1c8fa494323314f32) by Klemen@Haxor).
- Added fixes for ackley function ([6fae029](https://github.com/NiaOrg/NiaPy/commit/6fae029946987c49a63bfadaa75653f435f03e57) by Klemen@Haxor).
- Added fixes for benchmark ([0f2ede3](https://github.com/NiaOrg/NiaPy/commit/0f2ede3559c76547c5c88575433c0a7337cc50df) by Klemen@Haxor).
- Added fixes for utility for the task ([b64a370](https://github.com/NiaOrg/NiaPy/commit/b64a370a30b71603e3e7931566dc681691499899) by Klemen@Haxor).
- Added some fixes for arg parser ([a20be4a](https://github.com/NiaOrg/NiaPy/commit/a20be4a897a499d1204b334a0db3e6837b7d404d) by Klemen@Haxor).
- Added some fixes for runner test ([f2b9f8d](https://github.com/NiaOrg/NiaPy/commit/f2b9f8d90a3f1428cac5525265b559638f28420f) by Klemen@Haxor).
- Added import fix ([d1561c2](https://github.com/NiaOrg/NiaPy/commit/d1561c2f68b75109b8b06bbab245eb4c46a846a6) by Klemen@Haxor).
- Added firxes for utiliy test ([387bffb](https://github.com/NiaOrg/NiaPy/commit/387bffb208085fdd925dc6647a16d5a7f9bd9907) by Klemen@Haxor).
- Added fixes for buld ([e48f50a](https://github.com/NiaOrg/NiaPy/commit/e48f50a7bebef682fc1fc27797bf9ede06613b89) by Klemen@Haxor).
- Added some fixes for return ([a72cb7d](https://github.com/NiaOrg/NiaPy/commit/a72cb7d98f28eb9cbde2d100a6e867a7a23667e8) by Klemen@Haxor).
- Added fix for cyclic import ([5829e33](https://github.com/NiaOrg/NiaPy/commit/5829e33f79b93fa2093655b44e633923d774bf57) by Klemen@Haxor).
- Added fixes for SA algorithm for new interface ([97664c7](https://github.com/NiaOrg/NiaPy/commit/97664c7e76cd83a9d758431b6e185634578f5cb2) by Klemen@Haxor).
- Added fixes for NMM algorithm for new interface ([26910e7](https://github.com/NiaOrg/NiaPy/commit/26910e70188ce6317198c90f863000dc89d0fd41) by Klemen@Haxor).
- Added fixes for HC algorithm for new interface ([2641219](https://github.com/NiaOrg/NiaPy/commit/264121937c79bf7316a36fdab9d87ba1d19f8edf) by Klemen@Haxor).
- Added fixes for ASO algorithm for new interface ([1715bcd](https://github.com/NiaOrg/NiaPy/commit/1715bcd12393473c7da4358283eb495792e643b5) by Klemen@Haxor).
- Added new development algorithm ([fcad87d](https://github.com/NiaOrg/NiaPy/commit/fcad87daea504fe0d3418ac1ede9d3db284ca384) by Klemen@Haxor).
- Added development versions of two algorithms ([7e04413](https://github.com/NiaOrg/NiaPy/commit/7e044138aa204fd57734c5a4828c20543991eeb4) by Klemen@Haxor).
- Added fixes for jDE algorithm for new interface ([61e0bd5](https://github.com/NiaOrg/NiaPy/commit/61e0bd5c365ffe33846a815e23680d0f10ea1de7) by Klemen@Haxor).
- Added fixes for HDE algorithms for new interface ([0b75d5d](https://github.com/NiaOrg/NiaPy/commit/0b75d5d60fbad6d67bb2a1514371b814e19c3c3c) by Klemen@Haxor).
- Added fixes for HBA algorithm for new interface ([6fe0f24](https://github.com/NiaOrg/NiaPy/commit/6fe0f24c226785dbb1a454824d4eeb0a4be03aec) by Klemen@Haxor).
- Added development versions of algorithms to package ([9748819](https://github.com/NiaOrg/NiaPy/commit/9748819847725c9348b74ffc8b446e5185298166) by Klemen@Haxor).
- Added fixes for ABC algorithm for new interface ([9a6bdfd](https://github.com/NiaOrg/NiaPy/commit/9a6bdfdda83f79414379c3dc593a3217176eaa15) by Klemen@Haxor).
- Added some samll updates for error reporting and some other fixes ([194774e](https://github.com/NiaOrg/NiaPy/commit/194774e8b6560711cf1a44559add1681d154c054) by Klemen@Haxor).
- Added updated test case for algorithms ([74859ec](https://github.com/NiaOrg/NiaPy/commit/74859ec48f8f32d9441df463565ebcadf7c4bc52) by Klemen@Haxor).
- Added updated algorithm interface ([769da15](https://github.com/NiaOrg/NiaPy/commit/769da153f74d7ce164cd01b9a845d070d4e3988f) by Klemen@Haxor).
- add 3.8 python version to CI ([31014c2](https://github.com/NiaOrg/NiaPy/commit/31014c20d041f2c5ee665b8a31f656c30d57ec7f) by Grega Vrbančič).
- Added Cat Swarm Optimization algorithm (#216) ([a49e283](https://github.com/NiaOrg/NiaPy/commit/a49e283fb3346546f5e37a1eb64235e49b92d06a) by mihaelmika).
- added CS example in README ([428a1f2](https://github.com/NiaOrg/NiaPy/commit/428a1f239078df348eca50740369d1450faa2ff1) by firefly-cpp).
- Added fixes for fpa ([179f6e8](https://github.com/NiaOrg/NiaPy/commit/179f6e81f20c908637d791a0355c7185cbbe2713) by Klemen Berkovic).
- Added fix for python 2.7.15 ([10a48fb](https://github.com/NiaOrg/NiaPy/commit/10a48fb5908f55135c7851f8045a515768243cfc) by KlemenLapTop).
- Added new version of files with fixes. ([b520f7f](https://github.com/NiaOrg/NiaPy/commit/b520f7f9592dc28daec393d5daed2d30c3d5b88d) by KlemenLapTop).
- Added fixes for python2 ([590a330](https://github.com/NiaOrg/NiaPy/commit/590a33016da4cd0d92f64170f5167dd28cab5467) by KlemenLapTop).
- Added new version of file ([1e671df](https://github.com/NiaOrg/NiaPy/commit/1e671df861960d9c4e59c01209affa85046139d4) by Klemen Berkovic).
- Added fixes for pylint ([db47fd9](https://github.com/NiaOrg/NiaPy/commit/db47fd9653797615f6a63ef698234bff53ad47a8) by Klemen Berkovic).
- Added new version of flies ([4f93edf](https://github.com/NiaOrg/NiaPy/commit/4f93edf3ace976902f4fb348135811c21e12e497) by Klemen Berkovic).
- Added fixes ([e9aa5ef](https://github.com/NiaOrg/NiaPy/commit/e9aa5ef2d2ce16bcb663c69e2e10f47612964e4e) by KlemenLapTop).
- Added fixes for documentation, algorithms and tests ([7c82353](https://github.com/NiaOrg/NiaPy/commit/7c823530c9649da9266c5fff19c2c75292c3776f) by Klemen Berkovic).
- Added new version of files ([40644e8](https://github.com/NiaOrg/NiaPy/commit/40644e88c789057fbd651ef85ee5ff58249deae7) by KlemenLapTop).
- Added new versions of files. ([71efc4f](https://github.com/NiaOrg/NiaPy/commit/71efc4f78efce7a1837c30344edd3fc06410f345) by Klemen Berkovic).
- Added new version of files. ([041b18f](https://github.com/NiaOrg/NiaPy/commit/041b18f021ef244223790d30927012c4603ce1a2) by Klemen Berkovic).
- Added new version of file. ([2822e07](https://github.com/NiaOrg/NiaPy/commit/2822e07f76ac98e67d656aa944db8088abd64007) by Klemen Berkovic).
- Added fixes for ABC algorithm. ([fa792b6](https://github.com/NiaOrg/NiaPy/commit/fa792b62618955767daa23d8fb5db3bebda08ecb) by Klemen Berkovic).
- Added documentation fixes and new fixes for new population initialization. ([bfee01b](https://github.com/NiaOrg/NiaPy/commit/bfee01beef0e5330153115e6d870a57fdb4377c3) by KlemenLapTop).
- Added new documentation and fixes for new interaface used. ([043616b](https://github.com/NiaOrg/NiaPy/commit/043616b8f235b032336bbb1a0cff1d940c5ed810) by KlemenLapTop).
- Added new doumentation strigs and some fixes ([92aa1b4](https://github.com/NiaOrg/NiaPy/commit/92aa1b4a2f1cf52280f874c72f3ab7414936d3de) by KlemenLapTop).
- Added new fixes and documentation ([75f5f51](https://github.com/NiaOrg/NiaPy/commit/75f5f516b2a78d52a1a9f89ae55772bf5a6bf1be) by Klemen Berkovic).
- Added new documentation strings ([094f7e3](https://github.com/NiaOrg/NiaPy/commit/094f7e377ca8f03dfacc584ffcacdbc453df2762) by KlemenLapTop).
- Added documentations ([b4fdf79](https://github.com/NiaOrg/NiaPy/commit/b4fdf79eb7f8416799992764cbfdb7d5a69f589d) by Klemen Berkovic).
- Added new documentation fixes ([bc07a15](https://github.com/NiaOrg/NiaPy/commit/bc07a15d847f1f047dc5c00d3d3576cfd11b8582) by KlemenLapTop).
- Added new docoumentation and some fixes to algorithms ([0b649bc](https://github.com/NiaOrg/NiaPy/commit/0b649bc4a7ad0d21db2a5fb2b971f84c5c9e3680) by Klemen Berkovic).
- Added fixes for new Algorithm interface ([fa78942](https://github.com/NiaOrg/NiaPy/commit/fa78942d3e6ee2c8faf6cd8352fa7d43dd88c8de) by KlemenLapTop).
- Added fixes for new interface with genrator ([02f6ef1](https://github.com/NiaOrg/NiaPy/commit/02f6ef103c8db6db2c3e4de97b2161d6a28a9b60) by KlemenLapTop).
- Added fixes for new interface ([f70b0ea](https://github.com/NiaOrg/NiaPy/commit/f70b0ea047357f0d8830f56f2854fb5059be38e7) by KlemenLapTop).
- Added fixes to main interfaces so now we use generator ([2201eb3](https://github.com/NiaOrg/NiaPy/commit/2201eb374ef1a9ec8997c08fc971692900387ae2) by KlemenLapTop).
- Added fixes for yiealding and population initialization ([3c759ed](https://github.com/NiaOrg/NiaPy/commit/3c759ed26d1a849c3675cc37afd834b91d1cf825) by KlemenLapTop).
- Added fix for maximization ([468e040](https://github.com/NiaOrg/NiaPy/commit/468e0407685d1a0bf5d529cab41654629dea252a) by KlemenLapTop).
- Added some fixes ([709fca0](https://github.com/NiaOrg/NiaPy/commit/709fca0cdd170db451685139f4e5aa726a66877a) by Klemen_HomeHome_Home).
- Added fix based on tests ([a0befa8](https://github.com/NiaOrg/NiaPy/commit/a0befa83fb2ce426f27ba39916cce9b5a5802aa9) by Klemen_HomeHome_Home).
- Added new alogithm ([1257d52](https://github.com/NiaOrg/NiaPy/commit/1257d52219afe2fee4c122e85f48b3c3cb58c609) by Klemen Berkovic).
- Added pylint fixes ([fe2a83b](https://github.com/NiaOrg/NiaPy/commit/fe2a83b697736568a32d4c4a813254e0bc4edd23) by Klemen).
- Added new task and fix of parameters for DE algorith ([7897e7b](https://github.com/NiaOrg/NiaPy/commit/7897e7bc4ff7fe7c27a5431280390707af4ce4c6) by Klemen Berkovic).
- Added missing files ([d1d2c74](https://github.com/NiaOrg/NiaPy/commit/d1d2c745aeeb09f9329b9e3f219235970c15c4fa) by Klemen Berkovic).
- Added fixes for some algoritms ([64357ae](https://github.com/NiaOrg/NiaPy/commit/64357ae450ee2659d353a503e8438aeed81c07eb) by Klemen Berkovic).
- add scandir dev dependency (#176) ([e2b9f76](https://github.com/NiaOrg/NiaPy/commit/e2b9f76059b1aa408274c552519d5943bdf9fa6c) by Grega Vrbančič).
- Added pydocstyle fixes ([f8c2da9](https://github.com/NiaOrg/NiaPy/commit/f8c2da93fb69388f2e01111618272b4c30a53a81) by Klemen).
- Added missing space between operator ([224b2c4](https://github.com/NiaOrg/NiaPy/commit/224b2c48d6093981dae3290cf817a7e0a65b1f3d) by Klemen).
- Added new fixses for pylint ([038d95e](https://github.com/NiaOrg/NiaPy/commit/038d95ed5f6aee10a66003d237620185912b695f) by Klemen).
- Added small fixes for pycodestyle ([fc7ba6c](https://github.com/NiaOrg/NiaPy/commit/fc7ba6c48ae1c8de18193d315d8b45e4d6e291ed) by Klemen).
- Added fixes for pylint errors and warnings ([63569ae](https://github.com/NiaOrg/NiaPy/commit/63569ae90d9b44357fafdc20a666a973ab5d210f) by Klemen).
- Added fixes for new algorithms ([f98d68d](https://github.com/NiaOrg/NiaPy/commit/f98d68dd0efd8978db635abcbf2dc2ddca8cbc35) by Klemen).
- Added CS algorithm and test for this algorithm ([c16ad16](https://github.com/NiaOrg/NiaPy/commit/c16ad16110ec981b0ba0b315c2caf6e13e29f33c) by Klemen Berkovic).
- Added new CRO algorithm with tests for this algorithm ([5c5a885](https://github.com/NiaOrg/NiaPy/commit/5c5a885267cfe6664fd9a8d3ca51199a0a5c665b) by Klemen Berkovic).
- Added iterations counter to some of the algorithms ([08dfff6](https://github.com/NiaOrg/NiaPy/commit/08dfff60d9c4fe7d68e9d431f6ff9358e7781442) by Klemen).
- Added fixes for stopping conditions ([c7ee5be](https://github.com/NiaOrg/NiaPy/commit/c7ee5be49be552f528c6e7a7ce46c55e425c1215) by Klemen).
- Added stopping conditions ([6fc77f9](https://github.com/NiaOrg/NiaPy/commit/6fc77f9597762ebeac51d9274c10bda712768b3e) by Klemen).
- added package ([26f6196](https://github.com/NiaOrg/NiaPy/commit/26f61962747a24e2a81efdecc8deb5fc5aa928bf) by firefly-cpp).
- added mfo to readme ([a05c979](https://github.com/NiaOrg/NiaPy/commit/a05c9799ac4ce3fb2ff0f0893f2bf7087977f536) by kivancguckiran).
- added moth flame optimizer ([8cd6586](https://github.com/NiaOrg/NiaPy/commit/8cd6586a24630cd206fe73b8984edc2589abfa3e) by kivancguckiran).
- Add conda recipe ([27d19af](https://github.com/NiaOrg/NiaPy/commit/27d19af26186be27ba0fb09059e210e13fb3dd1b) by GregaVrbancic).
- Added new tests ([0e36e41](https://github.com/NiaOrg/NiaPy/commit/0e36e41abc49a37fa6cece5895cb714a86c5e537) by Klemen).
- Added python 3.7 environment to build systems ([cd372af](https://github.com/NiaOrg/NiaPy/commit/cd372afa940ce162cb7245e6ca3de646c5a6b435) by Klemen).
- Added dependencie for python environment ([887ee7b](https://github.com/NiaOrg/NiaPy/commit/887ee7b53cff07537cc52665cf00544dbe162f3c) by Klemen).
- Added dependecies ([376620f](https://github.com/NiaOrg/NiaPy/commit/376620ff105262568d4847f30d821b0a27384098) by Klemen).
- Added fixes for algorithms and added new tests ([56eba2a](https://github.com/NiaOrg/NiaPy/commit/56eba2a11d0249f9080334d0a9b63a27f0e8de67) by Klemen).
- Added authos for new algorithms and some algorithm fixes ([464efad](https://github.com/NiaOrg/NiaPy/commit/464efad069820d245a453c58fd871eadfff0c504) by Klemen).
- Added new interfaces for scaling the task ([fcc03ac](https://github.com/NiaOrg/NiaPy/commit/fcc03ac9036ea2773f5dadab5766a41dd8f2dcef) by Klemen).
- Added fixes for algorithms and new implementations of new algorithms ([feaf5bf](https://github.com/NiaOrg/NiaPy/commit/feaf5bfc4c29eb45894057f4d208cc0e65551640) by Klemen).
- Added new test cases ([a0ad8da](https://github.com/NiaOrg/NiaPy/commit/a0ad8da5e48595a8fcb39c61ea2c08e0298f244f) by Klemen).
- Added tests ([6f7b8fa](https://github.com/NiaOrg/NiaPy/commit/6f7b8fa80db5a76f5e9882e7cc10b529c96c3994) by Klemen).
- Added multiple seed option ([fc29c13](https://github.com/NiaOrg/NiaPy/commit/fc29c1301b534a11c182f366ae7076e20a4d1b38) by Klemen).
- Added implementation of hybrid algorithm ([35745e3](https://github.com/NiaOrg/NiaPy/commit/35745e35e84004179346c72c988171c1ffd7d30b) by Klemen).
- Added names of benchmarks ([16e0f40](https://github.com/NiaOrg/NiaPy/commit/16e0f400b5a0134edc7bde77566c7fe38092ed3a) by Klemen).
- Added fix for version testing ([079ca9b](https://github.com/NiaOrg/NiaPy/commit/079ca9bab6129b0074258962ad9db666f4b0efd9) by Klemen).
- Added new benchmark functions and added fixes ([774c9a8](https://github.com/NiaOrg/NiaPy/commit/774c9a8f423ef8e73f075195486e6c1255f66f7e) by Klemen).
- Added new Hybrid algorithms ([b6c50ed](https://github.com/NiaOrg/NiaPy/commit/b6c50edb526cfc37663f43e56f1599e2df28c876) by Klemen).
- Added fixes for new location of argparser ([2008541](https://github.com/NiaOrg/NiaPy/commit/2008541853a88ace0ff40da752f84230f3ee82c1) by Klemen).
- Added interface static method for getting name ([e5ff6e6](https://github.com/NiaOrg/NiaPy/commit/e5ff6e6e72a18f499dda8d57fcbb1b0f1e5b895e) by Klemen).
- Added algorithm fix and fix cli parser ([eb14da1](https://github.com/NiaOrg/NiaPy/commit/eb14da1bf6464cf02533b56f642dc2456c177cf6) by Klemen).
- Added CEC2014 and CEC2015 competitions ([89b952e](https://github.com/NiaOrg/NiaPy/commit/89b952e5674bd4c19ac71a8671d57ced5837ab32) by Klemen).
- added test algorithm ([f327d79](https://github.com/NiaOrg/NiaPy/commit/f327d79ed13c5003d7abffa40aefb7f1b5323219) by Klemen).
- Added cec14 data and test functions ([8a80036](https://github.com/NiaOrg/NiaPy/commit/8a80036957c7b80ceaa833ad45a3677a8c9d8627) by Klemen).
- Added full implementation of CMA-ES ([c6f3dcc](https://github.com/NiaOrg/NiaPy/commit/c6f3dcc11888d94cb9f1b58c2ee8567b7b9a61f4) by Klemen).
- Added CMA-ES algorithm ([62b33b5](https://github.com/NiaOrg/NiaPy/commit/62b33b59dd15f78aec3871b20a7a4b6c277ac43d) by Klemen).
- Added run example for simulated annealing ([e7e6888](https://github.com/NiaOrg/NiaPy/commit/e7e68880c3d929a76711370e3490eb9b04b8d90e) by Klemen).
- add docs dependency ([5078413](https://github.com/NiaOrg/NiaPy/commit/5078413d5e0d324b0db9a985c5db5d1d35830891) by GregaVrbancic).
- add missing dependences in Pipfile. add documentation section in the docs. add other algorithms packackage to the documentation ([753636d](https://github.com/NiaOrg/NiaPy/commit/753636db504df615c2c1d9285f9af035115de4fa) by GregaVrbancic).
- Added new ASO algorithm and added fix for FA algorithm ([78ccfd0](https://github.com/NiaOrg/NiaPy/commit/78ccfd046ed873de5f41f05db70bc68e643eae23) by Klemen).
- Added dependencies for coverage ([d3e9181](https://github.com/NiaOrg/NiaPy/commit/d3e91818ed5c80ef6f3ff2c0e1ad96c22be85602) by Klemen).
- added coverage dependencies ([4297bfd](https://github.com/NiaOrg/NiaPy/commit/4297bfd1b015c51bfd654846e7728718fa9e824c) by Klemen).
- Added Gravitational search algorithm ([88821a2](https://github.com/NiaOrg/NiaPy/commit/88821a28b5407aebe1a55517b629576c00d3c3c8) by Klemen).
- Added new examples. ([3706b6b](https://github.com/NiaOrg/NiaPy/commit/3706b6bfb6e88e534782f166e96959f1d1254ce0) by Klemen).
- Added fixses for ES1p1 algorithm for python2 ([d087755](https://github.com/NiaOrg/NiaPy/commit/d0877559fca014ffd41dff4e671a73e9e6494c5e) by Klemen).
- Added new dependencies and some Makefile fixes ([6e20425](https://github.com/NiaOrg/NiaPy/commit/6e204253d42f3660424b4dd001b1752ad6fb1c68) by Klemen).
- Added new tests and code style fix ([93f4cfe](https://github.com/NiaOrg/NiaPy/commit/93f4cfe474351a06ce530dc909a5b49b0bf7db34) by Klemen).
- Added jde with population reduction ([6c0a21f](https://github.com/NiaOrg/NiaPy/commit/6c0a21f3c65790e43da3cf531bfe299bc75f9947) by Flyzoor).
- Added implementation of MTSv1 algorithm ([3c9295a](https://github.com/NiaOrg/NiaPy/commit/3c9295a32d7753ae02c4bb4352687de9baf2b3a8) by Klemen).
- added to list of Contributors ([efdc701](https://github.com/NiaOrg/NiaPy/commit/efdc7015be8e5b005a38195b91863e903bbc196a) by Flyzoor).
- added IHC and SA algorithms ([f1d780d](https://github.com/NiaOrg/NiaPy/commit/f1d780deea83535de0fc3729551089cb4e18a78d) by Flyzoor).
- Added hillclimb and simulated anealing ([bfcc001](https://github.com/NiaOrg/NiaPy/commit/bfcc001a8e2ef5c348d2c91f3ee74721c0c5e97a) by jan.popic).
- Added MTS algorithm ([f25d3c3](https://github.com/NiaOrg/NiaPy/commit/f25d3c3cc50b5a16d25e34d2fd440fa9cadd5bc1) by Klemen).
- Added new NMM algorithm ([bbdb2e2](https://github.com/NiaOrg/NiaPy/commit/bbdb2e2276d823b7dafaffb96ff9fe0fd62e9137) by Klemen).
- Added new tests, fixes for pylint and fixes for algorithms ([b444b9f](https://github.com/NiaOrg/NiaPy/commit/b444b9fea9127e595e7206f97e3a9dee1ae47803) by Klemen).
- Added new dymFWA algorithm ([cfb739b](https://github.com/NiaOrg/NiaPy/commit/cfb739bd5247aa14fb6de7bc00061fbdbc89635e) by Klemen).
- Added new algorithm FWA and EFWA ([5413454](https://github.com/NiaOrg/NiaPy/commit/5413454623221f3cae325b1c7e66dd53c5fc09f7) by Klemen).
- Added matlab code implementation for KH algorithm ([414d523](https://github.com/NiaOrg/NiaPy/commit/414d523ce5a0b9c0db1f9aaa889c64b1ae209dd6) by Klemen).
- Added new fixes and implementation from matlab. ([f60645b](https://github.com/NiaOrg/NiaPy/commit/f60645b48fac85ed977b5b5a99fb186b8683a075) by Klemen).
- Added random generators to Algorithm ([65c200f](https://github.com/NiaOrg/NiaPy/commit/65c200f1ec416d00771e62694fb6443d2b1e73eb) by Klemen).
- Added Krill herd alogrithm ([9a088ff](https://github.com/NiaOrg/NiaPy/commit/9a088ffba4e10b706d22cb2021f3abf5cfe0dca6) by Klemen).
- Added option for maxsimization of objective function ([1b0ef65](https://github.com/NiaOrg/NiaPy/commit/1b0ef65d4b9aa3212d2107884b4af182087cede0) by Klemen).
- Added new  examples in benchmark functions ([78a604e](https://github.com/NiaOrg/NiaPy/commit/78a604ee3ad4936c35b244e6684af14e96077989) by Klemen).
- Added new test function and tests for them ([20a8a00](https://github.com/NiaOrg/NiaPy/commit/20a8a008082d9748734108af6f5144a08bfca616) by Klemen).
- Added some new selection operators for GA ([8d9d998](https://github.com/NiaOrg/NiaPy/commit/8d9d9982bd64933a8167d821dc2d8aec95ed8c7d) by Klemen).
- Added new test funcitons ([54d3185](https://github.com/NiaOrg/NiaPy/commit/54d3185941b30caf5d20842d79f80d6aa7b39a41) by Klemen).
- Added Glowworm Swarm Optimization algorithm with fixes ([4a80bcd](https://github.com/NiaOrg/NiaPy/commit/4a80bcd18bfcf74d0befb4692172d22a27df8146) by Klemen).
- Added new algorinh SCA and added some fixes for tests ([3439628](https://github.com/NiaOrg/NiaPy/commit/3439628e300f72c3f5c8fba3ceee33a26f875910) by Klemen).
- Added new class for population idividual ([7fe2385](https://github.com/NiaOrg/NiaPy/commit/7fe2385f1f6d7e9cacdd933843a622f9285e3457) by Klemen).
- Added Evolution Strategy algorith ([0076a37](https://github.com/NiaOrg/NiaPy/commit/0076a37469918088b3ac06622170a32d46f9b41f) by Klemen).
- Added new task for ploting and printing solutions of the algorithm run ([c305277](https://github.com/NiaOrg/NiaPy/commit/c305277ff4df90cc5541250abc9f6422d4beb247) by Klemen).
- Added MKEv3 algorithm and new tests ([45ed378](https://github.com/NiaOrg/NiaPy/commit/45ed3782017769ed6fb6234055ebfe9607324c53) by Klemen).
- added some mkev3 implementaation ([3c3bcb5](https://github.com/NiaOrg/NiaPy/commit/3c3bcb55fb2c1b8075ea973951978595b2910745) by Klemen).
- Added new algorithm ([9b38024](https://github.com/NiaOrg/NiaPy/commit/9b380244f3a3a7586f88d0b535a234246bc478e2) by Klemen).
- Added new mutation stategy for DE algorithm. ([da61277](https://github.com/NiaOrg/NiaPy/commit/da61277bc64ed50c4fc8e222318bf0fc62886251) by Klemen).
- Added new interface implementation ([dfa20de](https://github.com/NiaOrg/NiaPy/commit/dfa20de2584e100d99fbe75bca466e5857577b48) by Klemen).
- Added Algorithm implementation to ArtificialBeeColonyAlgorithm and test fixes ([4da4f79](https://github.com/NiaOrg/NiaPy/commit/4da4f791a1b39996782c8b2c2d530f4ec2dd7867) by Klemen).
- Added pylint disable settings ([7787e53](https://github.com/NiaOrg/NiaPy/commit/7787e5395068b8ea779ff238f6b2243737841b3b) by Klemen).
- Added new benchmark functions and test for new benchmark functions ([4298ef7](https://github.com/NiaOrg/NiaPy/commit/4298ef786936bd758456232b52dae8b096540d1a) by Klemen).
- Added new alogorithms to algorithm factory ([bb88610](https://github.com/NiaOrg/NiaPy/commit/bb88610cd14658030fe949df6b68ae48aac1be9d) by Klemen).
- Added new algorih with run example and tests for the algorithm ([8ccb4ef](https://github.com/NiaOrg/NiaPy/commit/8ccb4ef1eb6599da542f1f5622e0ac0c8802989f) by Klemen).
- Added camel algorithm with run example and tests for the algorithm ([5aefddd](https://github.com/NiaOrg/NiaPy/commit/5aefdddad5858bc2a7c8aa34ed516ceb9827fa82) by Klemen).
- Added new algoritm interface, added new test class and added new commiters ([fc8b5a1](https://github.com/NiaOrg/NiaPy/commit/fc8b5a11ff48213a67421009e92f59d86dfcd4d8) by Klemen).
- Added visualization for run_fa.py ([3c55ba9](https://github.com/NiaOrg/NiaPy/commit/3c55ba9f6cf7fda8c87127aab92fafd2dba591b6) by rhododendrom).

### Fixed

- Fixed flake8 versions ([85f1531](https://github.com/NiaOrg/NiaPy/commit/85f1531dfc4f2816ff5d418bf85febb0b8fe2e0b) by zStupan).
- Fix error loa.py ([ef77b5e](https://github.com/NiaOrg/NiaPy/commit/ef77b5e62cb867db910dc0695a0ca0711876b791) by AljoM).
- Fixed bug ([4e9afb4](https://github.com/NiaOrg/NiaPy/commit/4e9afb4a601303482a2296d5943fb0058f8a1934) by zStupan).
- Fixed csendes function. ([8b0c2d8](https://github.com/NiaOrg/NiaPy/commit/8b0c2d8ff16b1c9243424282c60f52c43a790974) by zStupan).
- fixed docs ([cb40a46](https://github.com/NiaOrg/NiaPy/commit/cb40a460d88c11981f6a0346c84be7170292b8c8) by zStupan).
- fixed maximization ([ba3d8aa](https://github.com/NiaOrg/NiaPy/commit/ba3d8aaf567a3e7333aa8b072748ae39d6516e20) by zStupan).
- Fixed Maximization (#329) ([a8efe76](https://github.com/NiaOrg/NiaPy/commit/a8efe76bbab1293d2d2876262acd29290fdd97b7) by zStupan).
- Fix typo in jade.py (#324) ([616b4eb](https://github.com/NiaOrg/NiaPy/commit/616b4eb0b45b9e429088157d3ea823e19f86e888) by Ikko Ashimine). Co-authored-by: Grega Vrbančič <grega.vrbancic@gmail.com>
- Fix detection of two digit Python version ([da2924f](https://github.com/NiaOrg/NiaPy/commit/da2924f57a88dd1e13e882eae23d82f2afa024a1) by Tomas Hrnciar).
- Fixed import error. ([09a6e7f](https://github.com/NiaOrg/NiaPy/commit/09a6e7f9c1d55788864bf962fc08ce596d000862) by zStupan).
- fixed linter errors ([bd75cf6](https://github.com/NiaOrg/NiaPy/commit/bd75cf656d66cf34a1825bcde3d908298800dfb7) by zStupan).
- fixed imports ([ff1317a](https://github.com/NiaOrg/NiaPy/commit/ff1317a832a3da34ab9cc9e89e7d9f217295f745) by zStupan).
- fixed error in _is_main_process_or_thread ([9f086db](https://github.com/NiaOrg/NiaPy/commit/9f086db4b37d6776b7496a0857da20412e9aed2b) by zStupan).
- fixed linting error ([716bace](https://github.com/NiaOrg/NiaPy/commit/716baceb6b88222d02f1a853a076d4671955f3cd) by zStupan).
- fixed run method ([1613f5e](https://github.com/NiaOrg/NiaPy/commit/1613f5ea883ef952907def626814f98dd30236b0) by zStupan).
- Fix flake8 Linting ([75f4029](https://github.com/NiaOrg/NiaPy/commit/75f40298b8506a276ed96918f8e4502ffb67392d) by Francisco J. Solis).
- Fixed ASO warnings ([7dc6d55](https://github.com/NiaOrg/NiaPy/commit/7dc6d55d0674c100a4aa0bc054264e65410dc1bd) by Francisco J. Solis).
- Fixed JADE algorithm ([c31a243](https://github.com/NiaOrg/NiaPy/commit/c31a243a5aa1e6b570ca49827e0d3b9733caa87e) by Francisco J. Solis).
- Fixed FA warnings ([e5c753f](https://github.com/NiaOrg/NiaPy/commit/e5c753fc496e5cd9da0f8023cf393e69a0349881) by Francisco J. Solis).
- Fixed ES warnings ([00aa68b](https://github.com/NiaOrg/NiaPy/commit/00aa68b7e251448c7c8bbe174fcf9ea3c047d020) by Francisco J. Solis).
- Fixed bug in Algorithm.runYield (#295) ([fed55ba](https://github.com/NiaOrg/NiaPy/commit/fed55bacb48e94351cdc7feca168e986beb575e9) by zStupan).
- Fixed BFOA implementation ([1bd84b9](https://github.com/NiaOrg/NiaPy/commit/1bd84b9517fb0993a030bd654a531936c06da752) by zStupan).
- Fixed spelling mistake in BFOA test ([194117d](https://github.com/NiaOrg/NiaPy/commit/194117dc3d9c61bcdd0dcac262a430ff2cc4eaf0) by zStupan).
- Fixed bug in AlgorithmTestCase.test_algorithm_run method where test would fail if nGEN or nFES were provided as arguments ([cffd57e](https://github.com/NiaOrg/NiaPy/commit/cffd57e8f331ffeb7b00c3cc63493f9aca0c7706) by zStupan).
- fix dependecy problems ([29440ba](https://github.com/NiaOrg/NiaPy/commit/29440baf26655d002a3b8877d3c6d7b0b9376c0a) by Grega Vrbančič).
- Fixed some LaTeX formulas (#279) ([d362d8c](https://github.com/NiaOrg/NiaPy/commit/d362d8cb051fc69b9a199cfba7f754c370c1006a) by sisco0).
- Fixed some latex related errors ([e929187](https://github.com/NiaOrg/NiaPy/commit/e92918779221b1f61728178d04b3f85a87d2687e) by Francisco J. Solis-Munoz).
- Fixing issues related to tests at infinity benchmark and NPAging DE. (#267) ([cea3b5f](https://github.com/NiaOrg/NiaPy/commit/cea3b5f1917a60cc39b4ac5552e58524a53dbe97) by sisco0).
- Fixing proportional function for ANpDETestCase ([365c24e](https://github.com/NiaOrg/NiaPy/commit/365c24e47bc52260c42f0e0b619f29b13a443996) by Francisco J. Solis-Munoz).
- Fix setup.py io ([b53a41f](https://github.com/NiaOrg/NiaPy/commit/b53a41f168b35a867a2569f7ad3e9856e1922c62) by Grega Vrbančič).
- Fix encoding issue ([cc4ce62](https://github.com/NiaOrg/NiaPy/commit/cc4ce627ca5881560569b2108c609560dbe62878) by Grega Vrbančič).
- Fix build_description, update README.rst ([d9be406](https://github.com/NiaOrg/NiaPy/commit/d9be406dd0e35016d9dbc475b5ba7bf4190122c9) by Grega Vrbančič).
- Fix ([0c877b3](https://github.com/NiaOrg/NiaPy/commit/0c877b3d818dde8673f5abaff7df752c18fcf2bb) by Grega Vrbančič).
- Fix typo ([1c81db5](https://github.com/NiaOrg/NiaPy/commit/1c81db55f0afa7993bd0b7ff6d1aa03f7279ef0b) by Grega Vrbančič).
- Fix runner exports (#254) ([fbcd30b](https://github.com/NiaOrg/NiaPy/commit/fbcd30b9f10e0c9d3378b0cc3db339e31e743ffb) by Grega Vrbančič).
- Fix GWO maximization ([19a69bb](https://github.com/NiaOrg/NiaPy/commit/19a69bb5e39db9d6a853ac34544734dbc1043b21) by Grega Vrbančič).
- Fix docs styles ([70589cc](https://github.com/NiaOrg/NiaPy/commit/70589cc2139d8ee75af6192940ccee3566a52665) by Grega Vrbančič).
- Fix algorithm utility to work with python2 and add tests ([b69dda7](https://github.com/NiaOrg/NiaPy/commit/b69dda740b5be4c7b239028d18ca79ac3dc4a869) by Grega Vrbančič).
- Fix for python 2.7 ([40ab52f](https://github.com/NiaOrg/NiaPy/commit/40ab52f8e3421bbab54a70039ca7e45e81793afb) by Klemen@Haxor).
- Fix unpacking issue ([a93dbeb](https://github.com/NiaOrg/NiaPy/commit/a93dbeb25971c7e5c260791f775ebdea74a7af64) by Grega Vrbančič).
- Fix python2 benchmark instance check ([089ebf7](https://github.com/NiaOrg/NiaPy/commit/089ebf73bccf9c20f0b158f7a7c243fe39f00ca2) by Grega Vrbančič).
- Fix issue with syntax error for python 2.7, add compatibility layer for queue ([d241fe9](https://github.com/NiaOrg/NiaPy/commit/d241fe99f5eeaaa2be8898310252a4f9412873ad) by Grega Vrbančič).
- Fix publish workflow (#236) ([71dfdfb](https://github.com/NiaOrg/NiaPy/commit/71dfdfbd00a4f9bdcead3d7ee243d60e545370c7) by Grega Vrbančič).
- Fix pypi README (#235) ([fa49027](https://github.com/NiaOrg/NiaPy/commit/fa490270df57827b74acd05305c9ceefb071dda8) by Grega Vrbančič).
- Fix bump2version (#234) ([ba42770](https://github.com/NiaOrg/NiaPy/commit/ba427700c17742a9930a721dcaacebcd9a8ec118) by Grega Vrbančič).
- Fix bump2version configuration ([6c73cbc](https://github.com/NiaOrg/NiaPy/commit/6c73cbcfda11539f2bc588793f8d32145ac92a55) by Grega Vrbančič).
- Fix for MTS algorihm for new interface ([d987ec9](https://github.com/NiaOrg/NiaPy/commit/d987ec90565382187e2fcce2f79b81caa69299c1) by Klemen@Haxor).
- Fixes comments in runner.py (#225) ([749dcdb](https://github.com/NiaOrg/NiaPy/commit/749dcdbdc8e08b1bc21ee68d6ac9091eab410f8b) by Grega Vrbančič). Related issues/PRs: [#211](https://github.com/NiaOrg/NiaPy/issues/211), [#211](https://github.com/NiaOrg/NiaPy/issues/211)
- fix comment. replace mutation and crossover with uniform one. (#223) ([ac3fd06](https://github.com/NiaOrg/NiaPy/commit/ac3fd06327018bffa3d1723fe80110d376372939) by Grega Vrbančič).
- fix runner nRuns issue (#222) ([aa984fa](https://github.com/NiaOrg/NiaPy/commit/aa984faf14774a93236c7ef6dd52f9b10d25038c) by Grega Vrbančič).
- Fixed unused import. ([5b1db5e](https://github.com/NiaOrg/NiaPy/commit/5b1db5e5f68512ad0414d4f165f131471fe22ffd) by RokPot).
- fix setup.py ([2999557](https://github.com/NiaOrg/NiaPy/commit/29995577608eeb48a4dd0d1becbfe81a014625a3) by Grega Vrbančič).
- fixed example ([0588f22](https://github.com/NiaOrg/NiaPy/commit/0588f228691a6ae32450319076abb1b1d08d8326) by firefly-cpp).
- Fixes (#203) ([a40ac08](https://github.com/NiaOrg/NiaPy/commit/a40ac08a4c06a13019ec5e39cc137461884928b0) by Klemen).
- fix pyup config ([fc300f0](https://github.com/NiaOrg/NiaPy/commit/fc300f05bd68cd800573afd6f96e6e0399fa6103) by Grega Vrbančič).
- fixed test and replaced todo ([d635cca](https://github.com/NiaOrg/NiaPy/commit/d635cca702578e3eaa462bbbd43d93b86613bf3b) by Luka).
- Fixes ([871bc4e](https://github.com/NiaOrg/NiaPy/commit/871bc4eec4fb036ac5009080a7ba4bf5b1e0347b) by KlemenLapTop).
- fix contributors table ([fd4ba4b](https://github.com/NiaOrg/NiaPy/commit/fd4ba4b85d512fbe29a900da7e08c4cd58a35aaf) by Grega Vrbančič).
- Fixed some DE algorithms ([522b191](https://github.com/NiaOrg/NiaPy/commit/522b19176ef2c0986bdcc8da15126d6283d6b722) by Klemen Berkovic).
- Fix for pylint for python 3.7 ([fb8339f](https://github.com/NiaOrg/NiaPy/commit/fb8339fa6a7dec336ae025cf5fdfd698d43e4d21) by Klemen).
- Fixes for pydocstyle ([7cc574e](https://github.com/NiaOrg/NiaPy/commit/7cc574e4e1438e52f46ab767c81c252e719d0d36) by Klemen).
- Fixes for pylint ([d308ec7](https://github.com/NiaOrg/NiaPy/commit/d308ec7e1dbb5039c1639fe61948b55891aaa539) by Klemen).
- fix scrutinizer python version ([22a09b2](https://github.com/NiaOrg/NiaPy/commit/22a09b2f4cfeedb4082b71cc7d6879804fe667dc) by Grega Vrbančič).
- fix dependency issue for matplotlib on python 2.7.* ([6914538](https://github.com/NiaOrg/NiaPy/commit/6914538bf60b874129707d34988fcf7234d82263) by Grega Vrbančič).
- fix dependency issue with matplotlib ([7329cf9](https://github.com/NiaOrg/NiaPy/commit/7329cf9d2e9c6b014608ae9ad922caadbaa8f6a1) by Grega Vrbančič).
- fix dependencies versions. version bump to 2.0.0rc4 ([9e12d63](https://github.com/NiaOrg/NiaPy/commit/9e12d632a32b24c24652627d65a141f956050e2f) by Grega Vrbančič).
- fix travis.yml ([7f8f35e](https://github.com/NiaOrg/NiaPy/commit/7f8f35efcc0c376880bd443eae1f7106ae53ab0d) by Grega Vrbančič).
- fix travis config for python 3.7 ([0d92488](https://github.com/NiaOrg/NiaPy/commit/0d92488ced9b6eada3e6408ed54c955d200f7c82) by Grega Vrbančič).
- fix meta.yaml to build generic  anaconda package ([953432e](https://github.com/NiaOrg/NiaPy/commit/953432e078d7714be663f8b06d680ccecd776493) by Grega Vrbančič).
- fixes recipe. add envs for ci tests. etc ([b165b73](https://github.com/NiaOrg/NiaPy/commit/b165b73c906cf19abceef94ca458848f23d12e6b) by Grega Vrbančič).
- Fixes for return when stopping criteria when searching for maxima of problem ([1344f58](https://github.com/NiaOrg/NiaPy/commit/1344f58764785f0d19dac9c0e82117badc57482b) by Klemen).
- Fixed issue where worse conditions are accepted. ([c82f43e](https://github.com/NiaOrg/NiaPy/commit/c82f43ea53c49ea916c5d27373d5d02b4f3e32ca) by kivanc guckiran).
- Fix for random number ([8c430c9](https://github.com/NiaOrg/NiaPy/commit/8c430c97a1b91a2a06c544d6a1ad22dfde8ce0e2) by Klemen).
- Fixes for structure change ([a2f7a02](https://github.com/NiaOrg/NiaPy/commit/a2f7a026d6a7f83c2604ee20abb505ce40c0a0ca) by Klemen).
- Fixes for CMA-ES ([9a0052b](https://github.com/NiaOrg/NiaPy/commit/9a0052bf7751f4e39a2d7999372cdfc18263eb49) by Klemen).
- Fix for tabu search ([435fa44](https://github.com/NiaOrg/NiaPy/commit/435fa44f328514bcf31735f6aa0dc4f42eccffc0) by Klemen).
- Fix for simulated annealing algorithm ([8d29ca4](https://github.com/NiaOrg/NiaPy/commit/8d29ca495d977611b0fa60f2037c035676adf9ee) by Klemen).
- Fixed readme and added Tabu search algorithm ([fd030c7](https://github.com/NiaOrg/NiaPy/commit/fd030c7b153ef267222de3d76fd5cce303cae944) by Klemen).
- fix rtd conf ([63544aa](https://github.com/NiaOrg/NiaPy/commit/63544aa8e1bb6c097bcae0d26fa16d8861a8dfca) by GregaVrbancic).
- fix pipfile ([91e6100](https://github.com/NiaOrg/NiaPy/commit/91e6100dec6ada52b7ecd4d047b863cddba44678) by GregaVrbancic).
- fix codestyle ([69e1cea](https://github.com/NiaOrg/NiaPy/commit/69e1ceaeb22dd3fc781f547e199b51943688717d) by GregaVrbancic).
- fix documentation comments to render properly in algorithms package ([bb846c4](https://github.com/NiaOrg/NiaPy/commit/bb846c41d4b103cae5c09b26375c307de074af1d) by GregaVrbancic).
- fixed formating of benchmark comments to properrly render documentation. ([bfc20d1](https://github.com/NiaOrg/NiaPy/commit/bfc20d177cf1a340de935eddb286ea02527548e4) by GregaVrbancic).
- fix dependencies listing in docs ([0883374](https://github.com/NiaOrg/NiaPy/commit/08833745ef1b63d6ff0040496d8a858a2a745863) by GregaVrbancic).
- Fix for dynFWA and added new dynFWA-G algorithm ([4945793](https://github.com/NiaOrg/NiaPy/commit/494579346032d0c2e74105770e87a053d730d056) by Klemen).
- Fixes for Gravitational search algorithm ([6425225](https://github.com/NiaOrg/NiaPy/commit/64252257b130a810f83682a53fd17b9a7972d338) by Klemen).
- Fix for ES(1+ 1) and moved new implementation of jDE ([50c64d0](https://github.com/NiaOrg/NiaPy/commit/50c64d0dd43ac4b5fdb5fdf6a80204f17a9d6a25) by Klemen).
- Fix of NMM algorithm ([4be9921](https://github.com/NiaOrg/NiaPy/commit/4be9921b62685472263ee70019bbf802001c49ed) by Klemen).
- Fix KH ([ec9e0d4](https://github.com/NiaOrg/NiaPy/commit/ec9e0d42e02c298016654beea5e2e96588bfdfb1) by Klemen).
- Fixes for KH algorithm ([13138b9](https://github.com/NiaOrg/NiaPy/commit/13138b9944fa992fb16645087cfc08f667032b4e) by Klemen).
- Fixed problem type usage in code ([5950feb](https://github.com/NiaOrg/NiaPy/commit/5950feb4b10a5a6d4f5ed5912f5cca3cc28d7014) by Klemen).
- Fixes for ES algorithms ([a0a377b](https://github.com/NiaOrg/NiaPy/commit/a0a377b7f586dd82a25525387347b661497e6330) by Klemen).
- Fixed problem in SCA algorithm, added beter solution fixing method ([ce83ad3](https://github.com/NiaOrg/NiaPy/commit/ce83ad30de6d81647c9e672ab95a91d7f9ff6c81) by Klemen).
- Fixes for GA algorithm. ([4b1229b](https://github.com/NiaOrg/NiaPy/commit/4b1229b23c542aa4c734cdead502305d8f3a05d7) by Klemen).
- Fix updating current position for particles in MKE algorithm ([32edd7e](https://github.com/NiaOrg/NiaPy/commit/32edd7e38849d4fa8083a7839108e27418d0efeb) by Klemen).
- Fixed DE algorithm and full implementation of mutational strategys ([1fddef9](https://github.com/NiaOrg/NiaPy/commit/1fddef95a7fb60dd1187afd60f51a7e82d38a6be) by Klemen).
- Fixes for pylint tests ([8550edd](https://github.com/NiaOrg/NiaPy/commit/8550edd764190086dd4934e2d2650bb7df5fa712) by Klemen).
- Fixes for pycodestyle ([c08c5b0](https://github.com/NiaOrg/NiaPy/commit/c08c5b019f4413bf4c5155e1620b78b8ca9ac8ce) by Klemen).
- fix failing build ([a20a84f](https://github.com/NiaOrg/NiaPy/commit/a20a84f0cba5d64df1f57d6bb88d828cdd0e827e) by GregaVrbancic).
- Fixed DE evaluations counter ([2ee5a31](https://github.com/NiaOrg/NiaPy/commit/2ee5a31a73d4a78b7386bbb1d3d35cc17cdf0a53) by Uroš Mlakar).
- Fix renamed PyPI package ([9eab232](https://github.com/NiaOrg/NiaPy/commit/9eab232f64bd2f0337ba874e9bb382db0b51cb8a) by Jace Browning).

### Changed

- Changed package name to lowercase ([3bb1286](https://github.com/NiaOrg/NiaPy/commit/3bb12864f5e68b4a7d202ce58ca9e228216e7a90) by zStupan).
- changed source of random generation, tests added ([0a23957](https://github.com/NiaOrg/NiaPy/commit/0a239575225a5b35c8e68e491f84840b84efe952) by Luka Pečnik).
- Changed usage of print to logger printing ([8f86c41](https://github.com/NiaOrg/NiaPy/commit/8f86c41b99421f5cb4aefc1d8c8e2d2f3301c888) by Klemen).

### Removed

- Removed vim comment ([f64ad78](https://github.com/NiaOrg/NiaPy/commit/f64ad78582d2d5550610a10a98ba224a3c11f32e) by zStupan).
- Removed Infinity function (duplicate of Csendes) ([94cca09](https://github.com/NiaOrg/NiaPy/commit/94cca093aa2b3e93be815b070d86aa8c38c49d6d) by zStupan).
- remove export directory (#327) ([cc77c26](https://github.com/NiaOrg/NiaPy/commit/cc77c26661e25a1c798c506183f6bfe36f7ad7c6) by zStupan).
- Remove ThrowingTask and CountingTask (#323) ([d396b0e](https://github.com/NiaOrg/NiaPy/commit/d396b0e39da97d7e9b80a3021abdb075cf92ee26) by zStupan).
- Removed algohm and benchmark utility classes. ([fedfd5f](https://github.com/NiaOrg/NiaPy/commit/fedfd5f94a029593d7ae78430e8c3bb2d757631b) by zStupan).
- removed type_parameters method, fixed examples. ([5c94493](https://github.com/NiaOrg/NiaPy/commit/5c9449325069ec9abdc667e5dc1a2c752644852a) by zStupan).
- removed statistics utility ([aaddf8d](https://github.com/NiaOrg/NiaPy/commit/aaddf8d4746805233d4b7131306e1eb8f156cfa4) by zStupan).
- removed __future__ imports ([3e67c4f](https://github.com/NiaOrg/NiaPy/commit/3e67c4f80e4ac8e3dee7a66c0100a605d21a51c9) by zStupan).
- removed duplicated tests ([3d068e3](https://github.com/NiaOrg/NiaPy/commit/3d068e33bba6a5b0ba7276e18bbc39b634e7776e) by zStupan).
- Removed scipy dependency ([333928a](https://github.com/NiaOrg/NiaPy/commit/333928abfbe522ef2f9dcbd279763bac89ebd95c) by zStupan).
- Removed unnecessary index reset in runIteration ([e5454c4](https://github.com/NiaOrg/NiaPy/commit/e5454c41dc3b01e6e610b8d94b42bbe16d6351ce) by zStupan).
- Remove PyLint and cleanup ([4fe4945](https://github.com/NiaOrg/NiaPy/commit/4fe4945debd4aea37419fe5b5413804569844381) by Grega Vrbančič).
- Remove pylint dependency from Pipfile ([107844b](https://github.com/NiaOrg/NiaPy/commit/107844b44ae6a16bbf63ed964f675059c392e5f2) by Grega Vrbančič).
- remove python 3.8 target, due to incompatibility issues with scipy and numpy libraries. ([4e5adca](https://github.com/NiaOrg/NiaPy/commit/4e5adca1b17da223968348ee3ddfc3689fe9f97a) by Grega Vrbančič).
- remove class which is not algorithm from list. ([bf6d5cd](https://github.com/NiaOrg/NiaPy/commit/bf6d5cdd5a2c204382194440a53fe1d9cd4b0e22) by Grega Vrbančič).
- Removed old files ([8c7636e](https://github.com/NiaOrg/NiaPy/commit/8c7636ea598a70c49bd17f9e434b30852b93b311) by KlemenLapTop).
- Remove unused algorithms from main files ([f9f576d](https://github.com/NiaOrg/NiaPy/commit/f9f576ddcd70d8c00e108ce7144dbd7121edb04a) by KlemenLapTop).
- Removed some bolted code ([f9968a7](https://github.com/NiaOrg/NiaPy/commit/f9968a7177a4b51a6d71c4e8a1a9cae33e4eb196) by KlemenLapTop).
- remove 3.7 env because of unsupported some dev dependencies ([061de34](https://github.com/NiaOrg/NiaPy/commit/061de340f6ce0ede0a5c62a701f928aadba632c5) by Grega Vrbančič).
- Removed newer verison of Python ([8a83382](https://github.com/NiaOrg/NiaPy/commit/8a83382be9a17b75c66e5f4f20b3699cd20fd596) by Klemen).
- Removed build files for cec competions ([f3f82df](https://github.com/NiaOrg/NiaPy/commit/f3f82df4e4f8def79a5c2ceb48ec0869aa7efb62) by Klemen).

## [1.0.1](https://github.com/NiaOrg/NiaPy/releases/tag/1.0.1) - 2018-03-21

<small>[Compare with 1.0.0](https://github.com/NiaOrg/NiaPy/compare/1.0.0...1.0.1)</small>

### Added

- add dependencies list to README with link to development dependencies list. ([35046d3](https://github.com/NiaOrg/NiaPy/commit/35046d37cff92e213c08e6bc678a0eb2e5246792) by GregaVrbancic).

### Fixed

- fix ([20148a9](https://github.com/NiaOrg/NiaPy/commit/20148a97f43ddbf3958af59d0d35547e749cf51e) by lucijabrezocnik).
- fix paper title ([3fdd630](https://github.com/NiaOrg/NiaPy/commit/3fdd630d6d3a41936a4f0ff3a68f53d6619d5b2c) by GregaVrbancic).
- fix paper styling ([8e8df85](https://github.com/NiaOrg/NiaPy/commit/8e8df85c42955fe2ed467fc302ee6c864c73fc25) by GregaVrbancic).

## [1.0.0](https://github.com/NiaOrg/NiaPy/releases/tag/1.0.0) - 2018-02-28

<small>[Compare with first commit](https://github.com/NiaOrg/NiaPy/compare/cd5a1ff3e1c9f426fde8b40a625abc654c5434c2...1.0.0)</small>

### Added

- add scripts for running all examples ([8de916b](https://github.com/NiaOrg/NiaPy/commit/8de916bfaa2591945233b48d05886eca0938fb06) by GregaVrbancic).
- add getting started guide ([df35aed](https://github.com/NiaOrg/NiaPy/commit/df35aed68a9d811f813749acee810fb2b60cd87b) by Grega Vrbančič).
- added test for PSO ([5a38f5e](https://github.com/NiaOrg/NiaPy/commit/5a38f5e490783581193ddc62d087811c4fe800b1) by firefly-cpp).
- add testing section to documentation ([c7e87bb](https://github.com/NiaOrg/NiaPy/commit/c7e87bba5b7fd8bd0765a02e1f403f870b55b74f) by GregaVrbancic).
- add documentation for support ([7d3542d](https://github.com/NiaOrg/NiaPy/commit/7d3542d7596a154ecc027046ab29c98384599756) by GregaVrbancic).
- add NiaPy logo to index ([20d09c3](https://github.com/NiaOrg/NiaPy/commit/20d09c3b0e299966b6710a9119621c5f1e752e32) by GregaVrbancic).
- adding documentation ([ae0285a](https://github.com/NiaOrg/NiaPy/commit/ae0285aba97c692fdf571bd722d678e95d888a1a) by GregaVrbancic).
- add full sphinx documentation structure. ([4a3495a](https://github.com/NiaOrg/NiaPy/commit/4a3495a791657a739170e3c965b8e31ff4e0ba7f) by GregaVrbancic).
- add basic class documentation for algorithms ([3878ff1](https://github.com/NiaOrg/NiaPy/commit/3878ff1db474b534df3b122f9c7eea497a98ca02) by GregaVrbancic).
- add .readthedocs.yml ([3351859](https://github.com/NiaOrg/NiaPy/commit/3351859e34b387a1abaa9fccf40df2790a7a0cc6) by GregaVrbancic).
- add basic documentation structure ([91ea6c9](https://github.com/NiaOrg/NiaPy/commit/91ea6c9ee5e920281caeefbbb14916ab85d22b10) by GregaVrbancic).
- add basic documentation using Sphinx ([a553637](https://github.com/NiaOrg/NiaPy/commit/a553637fde03e0611f2d8715c28205ac241bd9f6) by GregaVrbancic).
- add MinGW guide ([a25c743](https://github.com/NiaOrg/NiaPy/commit/a25c74329b20878f971ea2f7a3f85461a144f1a0) by GregaVrbancic).
- add os compatibillity fixes. ([600abd6](https://github.com/NiaOrg/NiaPy/commit/600abd6923629d09afe5cd6abf059ba593206e9e) by GregaVrbancic).
- add some mingw installation guide text ([14f24ac](https://github.com/NiaOrg/NiaPy/commit/14f24ac606316593331d9efc5a6b15aa95c3ec14) by GregaVrbancic).
- add beginning of begginers guide. ([b9bb231](https://github.com/NiaOrg/NiaPy/commit/b9bb23186edcaab2244c911fbd3ff5bbaf541219) by Grega Vrbančič).
- Add ABC example to README.md ([44f58f0](https://github.com/NiaOrg/NiaPy/commit/44f58f047cfc252359f4813b74f7d53de0211602) by Grega Vrbančič).
- add basic latex export ([3ed416a](https://github.com/NiaOrg/NiaPy/commit/3ed416a695636a64b51dfa75638219415f835dc6) by GregaVrbancic).
- add comment of arguments for fpa.py ([cb973fb](https://github.com/NiaOrg/NiaPy/commit/cb973fb908dd42981b1715ada3014430d424a132) by rhododendrom).
- add tabulate dependency. ([d34352e](https://github.com/NiaOrg/NiaPy/commit/d34352eab56f4ad1a1bb69d2637673153d668dc7) by GregaVrbancic).
- add runner export to xlsx ([ad347e9](https://github.com/NiaOrg/NiaPy/commit/ad347e9443746845bbf12c0c53d63eea4228b50e) by GregaVrbancic).
- add runner fixes. add runner export to json ([43a8f00](https://github.com/NiaOrg/NiaPy/commit/43a8f0082c20439077cf4413a334156f017177b1) by GregaVrbancic).
- add abc to runner ([b1157c1](https://github.com/NiaOrg/NiaPy/commit/b1157c1943a1ed6077a04d8c8a32bce1bdfc9f55) by GregaVrbancic).
- add entries in README.md ([1ad4bd0](https://github.com/NiaOrg/NiaPy/commit/1ad4bd013d16659a157fa31c61931ec92012be3b) by GregaVrbancic).
- add schwefel variation implementations. ([2e9ff89](https://github.com/NiaOrg/NiaPy/commit/2e9ff89b1af22af2bf72eb492385878a7b2e357f) by GregaVrbancic).
- add whitley function implementation ([8d05b28](https://github.com/NiaOrg/NiaPy/commit/8d05b28a69029f7c377dbd5e42e6edbca30cdf3f) by GregaVrbancic).
- add contributors list to README.md ([7b2c59a](https://github.com/NiaOrg/NiaPy/commit/7b2c59a373c5b67539bfdc36cc58ae686c259b1f) by Grega Vrbančič).
- Added jDE,PSO,ABC,GA(buggy code) ([0f1e3a6](https://github.com/NiaOrg/NiaPy/commit/0f1e3a690153c12d696b3a35e7db4a15c067981d) by Uroš Mlakar).
- add support for all algorithms in Runner. add example usage with test. ([95ce127](https://github.com/NiaOrg/NiaPy/commit/95ce127f5ec54a7c9570f4cc146cf5be4a01b5af) by GregaVrbancic).
- add support for custom benchmark in runner. ([8f058c6](https://github.com/NiaOrg/NiaPy/commit/8f058c6020c07fa68bbfe170d2583913713f9d23) by GregaVrbancic).
- add support for DE algorithm ([791eb24](https://github.com/NiaOrg/NiaPy/commit/791eb24699c5d6198be2cb5b5f1ff32a5f739ea4) by Grega Vrbančič).
- add basic structure for runner ([20e4f29](https://github.com/NiaOrg/NiaPy/commit/20e4f291aed300984ed92cb73f93a30a4a422fb8) by GregaVrbancic).
- add modified algorithm implementation  (#17) ([b39ade5](https://github.com/NiaOrg/NiaPy/commit/b39ade59922e77897ae703afed09f1248dd3aba8) by Grega Vrbančič).
- add fpa example. update README.md with example. ([f9c33ec](https://github.com/NiaOrg/NiaPy/commit/f9c33ec320a4acac1f8991d123fd97a438b95995) by GregaVrbancic).
- add benchmarks module ([9d22ae6](https://github.com/NiaOrg/NiaPy/commit/9d22ae63c566893585aea6e3f0a64116ef1ffada) by GregaVrbancic). 	modified: NiaPy/__init__.py, 	new file: NiaPy/benchmarks/__init__.py, 	modified: NiaPy/benchmarks/rastrigin.py, 	modified: NiaPy/benchmarks/rosenbrock.py, 	modified: NiaPy/benchmarks/sphere.py
- add missing test file ([9a9c510](https://github.com/NiaOrg/NiaPy/commit/9a9c510295d459ee7e5dd0bfe4f757d4f4ace282) by GregaVrbancic).
- add simple test ([d241db1](https://github.com/NiaOrg/NiaPy/commit/d241db16e7848186387a86755b30da1b855ee6a8) by GregaVrbancic).
- add PR and issue templates. add some documentation ([f528731](https://github.com/NiaOrg/NiaPy/commit/f528731fa3a227485df1dddce0c4710d42ad8ca3) by Grega Vrbančič).
- added reference for DE ([dfab1a6](https://github.com/NiaOrg/NiaPy/commit/dfab1a634ab8b9ecc9ab3e26c802bdd34d6b2c50) by firefly-cpp).
- add needed dependencies (#7) ([8c5564c](https://github.com/NiaOrg/NiaPy/commit/8c5564c11c9affd9e8f025cb3b4f909a1c839331) by Grega Vrbančič).
- adding flower pollination algorithm ([0fec37f](https://github.com/NiaOrg/NiaPy/commit/0fec37f9483f0bf0a4fab625356ad3a41028c685) by rhododendrom).
- add hybrid bat algorithm implementation with example ([2c86e04](https://github.com/NiaOrg/NiaPy/commit/2c86e043717e01bac591d435b8cf6f02fd40ecb9) by GregaVrbancic).
- add content to README.md ([6c153a8](https://github.com/NiaOrg/NiaPy/commit/6c153a849b16a1063dd8385b35f036467757f888) by GregaVrbancic).
- add 2.7.14 python environment to .travis.yml ([abbcb45](https://github.com/NiaOrg/NiaPy/commit/abbcb45474024700e7a90d33ebc35d07e5be7f94) by GregaVrbancic).
- add featuring algorithms in README.md ([56b3891](https://github.com/NiaOrg/NiaPy/commit/56b3891821b33f241bc88b2d599afa7be92336fa) by GregaVrbancic).
- add disclaimer to README.md ([893a1b9](https://github.com/NiaOrg/NiaPy/commit/893a1b93348586cd9719d3152856205e2e8f9c0d) by GregaVrbancic).

### Fixed

- fix algorithms docs ([d885664](https://github.com/NiaOrg/NiaPy/commit/d885664e3ac1a31cf63263a7b16962a1d17c9aab) by GregaVrbancic).
- fix README.rst ([667b018](https://github.com/NiaOrg/NiaPy/commit/667b018199683058136f6f4e67e4932ac7413f46) by GregaVrbancic).
- fix cs code style ([a145abf](https://github.com/NiaOrg/NiaPy/commit/a145abfd82d9548aedaf0b71c1d594b16d2b0e79) by Grega Vrbančič).
- fixes PyPI project description style ([1fb9b90](https://github.com/NiaOrg/NiaPy/commit/1fb9b9033dccc0bb72e7672455c0c2da6545119b) by GregaVrbancic).
- fixes image issue in PyPI project description ([bf90995](https://github.com/NiaOrg/NiaPy/commit/bf90995232af990e920a2ba2009594a4fc5da787) by GregaVrbancic).
- fixes build scripts. version bump. ([8dda8e5](https://github.com/NiaOrg/NiaPy/commit/8dda8e5cc8c9a44bb0ec7ea51028d3f1a9008a7b) by GregaVrbancic).
- fixes PyPI project description. version bump. ([f0c7b5c](https://github.com/NiaOrg/NiaPy/commit/f0c7b5c1bac6743e5e03c676286980af931bd3af) by GregaVrbancic).
- fix ([8bdee89](https://github.com/NiaOrg/NiaPy/commit/8bdee890fcd529c64c33839c1836db94d0eb3803) by Lucija Brezočnik).
- fix code for python versions compatibillity ([94d605f](https://github.com/NiaOrg/NiaPy/commit/94d605fe14da9cd9b471ca5bb86d78aec5e8ed6c) by GregaVrbancic).
- fix call method ([219d691](https://github.com/NiaOrg/NiaPy/commit/219d691d337c1dadc7cd4daea0a8e1bbf45b2fb3) by GregaVrbancic).
- fix code style issues ([44eeb0b](https://github.com/NiaOrg/NiaPy/commit/44eeb0b3f6113e876da0e5d67f623a6dd0c8b6a0) by GregaVrbancic).
- fix build ([f8dab84](https://github.com/NiaOrg/NiaPy/commit/f8dab84a9a84c6bb5a9315ca07c3052edee53309) by Lucija Brezočnik).
- fix docs ([e9c4c60](https://github.com/NiaOrg/NiaPy/commit/e9c4c608bb4fc7bea49524da84004a5d16d7a929) by Grega Vrbančič).
- fixes on jDE ([ef5dfcf](https://github.com/NiaOrg/NiaPy/commit/ef5dfcf6607b61602cf6ca2a25b61c4a3fdd1342) by firefly-cpp).
- fixes ([f4b2673](https://github.com/NiaOrg/NiaPy/commit/f4b2673a60f2076ebb012fefc02c480fb98a3c4f) by Grega Vrbančič).
- fix code style ([06d7c71](https://github.com/NiaOrg/NiaPy/commit/06d7c7189b6e952dd4fe37cc8e3d785ced2013c0) by Grega Vrbančič).
- Fixed some problems in CS ([062855b](https://github.com/NiaOrg/NiaPy/commit/062855ba0473cfb9e08f1d587ad8f4edec04c2c9) by rhododendrom).
- fix auto build docs ([ecf9a4e](https://github.com/NiaOrg/NiaPy/commit/ecf9a4e347ddad8d7f306c84d6b400db4b22a397) by GregaVrbancic).
- fix docs build ([97359ea](https://github.com/NiaOrg/NiaPy/commit/97359ea27e18938f6358563d26acf0db55ad52ec) by GregaVrbancic).
- fix indent ([b56c412](https://github.com/NiaOrg/NiaPy/commit/b56c412700b9e741a02ff3fa62a68edde3eae9be) by lucijabrezocnik).
- fix codestyle ([b3bc7ab](https://github.com/NiaOrg/NiaPy/commit/b3bc7abee38f744daaccce48d007c3f610081de0) by Grega Vrbančič).
- fixing codestyle ([6f7de3b](https://github.com/NiaOrg/NiaPy/commit/6f7de3b203607fa2ae4bccea50fa80c066c925dc) by Grega Vrbančič).
- Fixed evals, added cuckoo search ([372ddbe](https://github.com/NiaOrg/NiaPy/commit/372ddbe8998b3fc18439688ae860308410ee92e2) by Uroš Mlakar).
- fix issues ([dbf2c1f](https://github.com/NiaOrg/NiaPy/commit/dbf2c1f9b76aa6193cdabe4dac93ba191218d5b1) by Lucija Brezočnik).
- fix setup.py ([a86d191](https://github.com/NiaOrg/NiaPy/commit/a86d191198cb9cf3dbc78218278ae0e1e64f3339) by GregaVrbancic).
- fix division by 0 ([0e9e112](https://github.com/NiaOrg/NiaPy/commit/0e9e1124a72e36f0b6aaf5114da137e9e619eba6) by GregaVrbancic).
- fix latex export ([6f8895d](https://github.com/NiaOrg/NiaPy/commit/6f8895ddc3a5ba8c53a51ba2c83080fe1f6f9af6) by GregaVrbancic).
- fix code style of function tests ([d37a920](https://github.com/NiaOrg/NiaPy/commit/d37a920283b8310dcfc32550941d76718cf25192) by GregaVrbancic).
- fixed ([d27d2c8](https://github.com/NiaOrg/NiaPy/commit/d27d2c8aafd9b42bcc76b00cbde850de2d318ab9) by lucijabrezocnik).
- fix code style syntax ([613bd03](https://github.com/NiaOrg/NiaPy/commit/613bd03ac1275f09cb4f9e1888929f5296a20a45) by Grega Vrbančič).
- fix merge ([1253298](https://github.com/NiaOrg/NiaPy/commit/1253298405498701c0468dac60e2cd06542a9a2a) by GregaVrbancic).
- fix code style and comment ([116ff3a](https://github.com/NiaOrg/NiaPy/commit/116ff3a7c8e0bba50e1bb12b01681208e79b0247) by GregaVrbancic).
- fix bounds for sphere function ([d669d11](https://github.com/NiaOrg/NiaPy/commit/d669d11ab9904b576251e5a9a2a47c0bc8e10b93) by GregaVrbancic).
- fix issues with benchmarks. ([58badd2](https://github.com/NiaOrg/NiaPy/commit/58badd2ad4c5565751339a9118aba04a1826ee0e) by GregaVrbancic).
- fix logger ([f6ac839](https://github.com/NiaOrg/NiaPy/commit/f6ac839ffdd6fc2ff31148d0dcbf28916f335c64) by GregaVrbancic).
- fix old class notation ([a1bc347](https://github.com/NiaOrg/NiaPy/commit/a1bc347752dae41222da5dff3c9958348bc39354) by GregaVrbancic).
- fix test code style ([4a4df88](https://github.com/NiaOrg/NiaPy/commit/4a4df88bbea889b066e02a6704d46e64945d7886) by GregaVrbancic).
- fixing indentation ([c80aa38](https://github.com/NiaOrg/NiaPy/commit/c80aa38fd3aa8bd4988867c3af8c0d84a170cae5) by firefly-cpp).

### Changed

- changes ([951a224](https://github.com/NiaOrg/NiaPy/commit/951a224aad100fbfb1c3b9f44a7c7b7348ab7df6) by firefly-cpp).
- changes in PSO ([e3f0066](https://github.com/NiaOrg/NiaPy/commit/e3f00661facb32f0c08fd17ea5e450dea62d80c9) by firefly-cpp).
- changes in DE & jDE ([b579a8a](https://github.com/NiaOrg/NiaPy/commit/b579a8ab418001d5360d086cf0e5d99dc9eef745) by rhododendrom).
- changes in CS ([30cd1af](https://github.com/NiaOrg/NiaPy/commit/30cd1aff1ee688c3f217abb232f8bc428dd158d1) by rhododendrom).
- changes in README ([df761d8](https://github.com/NiaOrg/NiaPy/commit/df761d8d57392357f58b3fa1ca84278de12a1a13) by firefly-cpp).
- changes in FA, HBA ([f6685cf](https://github.com/NiaOrg/NiaPy/commit/f6685cfd903c94d5ca7fe5314a45c66d74c6b84c) by firefly-cpp).
- changed FPA ([6c9f445](https://github.com/NiaOrg/NiaPy/commit/6c9f4458bb2b69270aca552a887c6b46e351a863) by firefly-cpp).
- changed gwo ([246d84e](https://github.com/NiaOrg/NiaPy/commit/246d84e01b268c6188cbcb36d38ce23918efd8f5) by firefly-cpp).

### Removed

- remove print ([ab9582f](https://github.com/NiaOrg/NiaPy/commit/ab9582fcab234d9e0e173ce1ea229880d1fdb618) by firefly-cpp).
- remove tabulate dependency ([9ed388b](https://github.com/NiaOrg/NiaPy/commit/9ed388b82ff17da0646997c5983fa2cbe3864fd0) by GregaVrbancic).

## [2.6.1](https://github.com/NiaOrg/NiaPy/releases/tag/2.6.1) - 2025-11-24

<small>[Compare with v2.6.0](https://github.com/NiaOrg/NiaPy/compare/v2.6.0...2.6.1)</small>

## [v2.6.0](https://github.com/NiaOrg/NiaPy/releases/tag/v2.6.0) - 2025-11-21

<small>[Compare with v2.5.2](https://github.com/NiaOrg/NiaPy/compare/v2.5.2...v2.6.0)</small>

### Fixed

- fix: dependecies and conda build (#720) ([2f86304](https://github.com/NiaOrg/NiaPy/commit/2f86304188d1ce8b4f511f65949711a82ab2bf97) by Grega Vrbančič). Co-authored-by: Copilot <175728472+Copilot@users.noreply.github.com>, Co-authored-by: Copilot <198982749+Copilot@users.noreply.github.com>, Co-authored-by: GregaVrbancic <1894788+GregaVrbancic@users.noreply.github.com>

## [v2.5.2](https://github.com/NiaOrg/NiaPy/releases/tag/v2.5.2) - 2025-01-06

<small>[Compare with v2.5.1](https://github.com/NiaOrg/NiaPy/compare/v2.5.1...v2.5.2)</small>

### Fixed

- Fix ([54ef8df](https://github.com/NiaOrg/NiaPy/commit/54ef8df9166e8df9518ec4f0a3faca09a7d4ee86) by Grega Vrbančič).
- fix dependabot config ([109563f](https://github.com/NiaOrg/NiaPy/commit/109563f3b51ba16ff809ae9cffc2f7f2e8c1ded3) by Grega Vrbančič).
- Fix numpy 2.0 compatibility in ILSHADE implementation ([99cb246](https://github.com/NiaOrg/NiaPy/commit/99cb246ed483d5961d4ff17395732abcb85dced1) by Iztok Fister Jr.).

## [v2.5.1](https://github.com/NiaOrg/NiaPy/releases/tag/v2.5.1) - 2024-10-29

<small>[Compare with v2.3.1](https://github.com/NiaOrg/NiaPy/compare/v2.3.1...v2.5.1)</small>

### Added

- added run and test files ([362f5a9](https://github.com/NiaOrg/NiaPy/commit/362f5a933a149f76c1f9c421c44938f97c162e54) by Grega).

### Fixed

- fix: scout bee phrase of ABC ([81a4fd9](https://github.com/NiaOrg/NiaPy/commit/81a4fd92ea3834a0224835639aaf706eeb2340e0) by 陈薛强).
- fixed comma __init__.py ([2c6e4f2](https://github.com/NiaOrg/NiaPy/commit/2c6e4f29ef686102fedea8e4cc5e7039b2d0ced6) by GregaRubin).
- fixed numpy compatibility errors ([6ba82fa](https://github.com/NiaOrg/NiaPy/commit/6ba82fa28fb68644b2cee16976fd69d834709001) by zStupan).

## [v2.3.1](https://github.com/NiaOrg/NiaPy/releases/tag/v2.3.1) - 2024-05-17

<small>[Compare with v2.3.0](https://github.com/NiaOrg/NiaPy/compare/v2.3.0...v2.3.1)</small>

### Fixed

- fix: workflow for publishing to pypi ([9e61439](https://github.com/NiaOrg/NiaPy/commit/9e61439fb080b72deec22e8e96c7bd20772b981a) by Grega Vrbančič).

## [v2.3.0](https://github.com/NiaOrg/NiaPy/releases/tag/v2.3.0) - 2024-05-17

<small>[Compare with v2.2.0](https://github.com/NiaOrg/NiaPy/compare/v2.2.0...v2.3.0)</small>

## [v2.2.0](https://github.com/NiaOrg/NiaPy/releases/tag/v2.2.0) - 2024-05-17

<small>[Compare with 2.1.0](https://github.com/NiaOrg/NiaPy/compare/2.1.0...v2.2.0)</small>

### Added

- add example code ([de3a522](https://github.com/NiaOrg/NiaPy/commit/de3a5229dfd366634ab0321e6421ba9817519450) by zStupan).

### Removed

- Remove TestingTask class ([d783f69](https://github.com/NiaOrg/NiaPy/commit/d783f69f6049c9baa6dc79189c47e1ac16d96a75) by zStupan).

## [2.1.0](https://github.com/NiaOrg/NiaPy/releases/tag/2.1.0) - 2023-12-19

<small>[Compare with 2.0.5](https://github.com/NiaOrg/NiaPy/compare/2.0.5...2.1.0)</small>

### Added

- Add repology badge ([6d56ff5](https://github.com/NiaOrg/NiaPy/commit/6d56ff579d42c5a4960f7ff5e7d482628bdb3967) by Iztok Fister Jr).
- Added pyproject.toml and poetry lock ([f459f56](https://github.com/NiaOrg/NiaPy/commit/f459f56152fa8da1e027d125233f44931706bff0) by zStupan).
- added before_run and after_run callbacks. added a reference to the algorithm in Callback class ([f54f7c2](https://github.com/NiaOrg/NiaPy/commit/f54f7c2008a20eee90ce1447406bfd7e3fa9dcab) by zStupan).
- added callback example ([ea82514](https://github.com/NiaOrg/NiaPy/commit/ea82514dff8aa252652c7f7dd7ad059d91721c92) by zStupan).
- Added callbacks, removed the run_task and iteration_generator methods, moved functionallity to Algorithm.run ([cc08dac](https://github.com/NiaOrg/NiaPy/commit/cc08dac1163f96bb6ee2ed394a333ebe730b2582) by zStupan).

### Fixed

- fixed tests ([a9e68b4](https://github.com/NiaOrg/NiaPy/commit/a9e68b4f9f3926aaa5ee586c0fc69a0fc597bf90) by zStupan).
- fix pypi workflow ([5966cf3](https://github.com/NiaOrg/NiaPy/commit/5966cf330a89ec282008d0395cab47e4261b7e89) by zStupan).
- fix docs warnings ([ab71ddc](https://github.com/NiaOrg/NiaPy/commit/ab71ddcd5b840fdc4032eeec44d37f9be8be91c0) by zStupan).

### Removed

- removed unused files ([a48d1ff](https://github.com/NiaOrg/NiaPy/commit/a48d1ffd342aea27dbb1f81780acca7ed8fddce5) by zStupan).
- remove pytest-custom-exit-code plugin ([90a15ed](https://github.com/NiaOrg/NiaPy/commit/90a15ed1b9cb85c399616370d9f76f182ef59f43) by zStupan).

## [2.0.5](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.5) - 2023-03-26

<small>[Compare with 2.0.4](https://github.com/NiaOrg/NiaPy/compare/2.0.4...2.0.5)</small>

### Fixed

- fixed exporting to excel ([45d0e5f](https://github.com/NiaOrg/NiaPy/commit/45d0e5ff3f0d327b21d35704af49b76370bc5da2) by zStupan).

## [2.0.4](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.4) - 2022-11-20

<small>[Compare with 2.0.3](https://github.com/NiaOrg/NiaPy/compare/2.0.3...2.0.4)</small>

### Fixed

- Fix lint errors ([51d46b2](https://github.com/NiaOrg/NiaPy/commit/51d46b22dbda926b8d69e8dbfedd8f3099db1d44) by zStupan).

## [2.0.3](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.3) - 2022-09-03

<small>[Compare with 2.0.2](https://github.com/NiaOrg/NiaPy/compare/2.0.2...2.0.3)</small>

### Fixed

- Fix issue with verions ([8c2db3e](https://github.com/NiaOrg/NiaPy/commit/8c2db3edac1b853facc90f1eaffc41e21b45a64d) by Grega Vrbančič).
- fixes in lshade.py ([25704ba](https://github.com/NiaOrg/NiaPy/commit/25704bae949238ef41ad93513c830554b45381bd) by Ales).
- fixes in  shade.py ([e6e5a4a](https://github.com/NiaOrg/NiaPy/commit/e6e5a4a37af903e081e7598718e4923b94886b0b) by Ales).

## [2.0.2](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.2) - 2022-05-22

<small>[Compare with 2.0.1](https://github.com/NiaOrg/NiaPy/compare/2.0.1...2.0.2)</small>

### Added

- Added get_parameters to ParticleSwarmOptimization ([9a392f6](https://github.com/NiaOrg/NiaPy/commit/9a392f60431ffa8069bc981257e1178627fbf315) by zStupan).

### Fixed

- Fix get_parameters ([c8acca8](https://github.com/NiaOrg/NiaPy/commit/c8acca835654449c08240416bb04cc075f883a28) by zStupan).

## [2.0.1](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.1) - 2022-03-05

<small>[Compare with 2.0.0](https://github.com/NiaOrg/NiaPy/compare/2.0.0...2.0.1)</small>

### Added

- Add instructions for install from AUR ([e437349](https://github.com/NiaOrg/NiaPy/commit/e43734905f8c60356b5e824f9f2ae0eec15a73c6) by Carlos Aznarán Laos).
- Add nice badge for showing the total downloads of this package (#370) ([08f24ff](https://github.com/NiaOrg/NiaPy/commit/08f24ffc79fe324bc9c66ee7186ef98633026005) by firefly-cpp). Co-authored-by: Grega Vrbančič <grega.vrbancic@gmail.com>
- Add incremental testing to main workflow supported with cache (#369) ([652f482](https://github.com/NiaOrg/NiaPy/commit/652f482c1212d60ffa156eeadd712a5a7b20b9c9) by Grega Vrbančič).
- Add pytest-testmon to reduce the execution time of tests. (#366) ([906db6c](https://github.com/NiaOrg/NiaPy/commit/906db6cbd082ebb3b4ac8f96e969914fba1860da) by Grega Vrbančič).

### Fixed

- fix formatting ([5b2c174](https://github.com/NiaOrg/NiaPy/commit/5b2c174c5d8c085191be1cea4dbbac1547cc4f90) by zStupan).
- Fix example ([9f0d807](https://github.com/NiaOrg/NiaPy/commit/9f0d8070946d3799cb94343b7d7821536ba27aea) by zStupan).
- fix broken flake8 ([6433e0e](https://github.com/NiaOrg/NiaPy/commit/6433e0e00857c530cdccc1d3e6c99e5b4b47a360) by zStupan).
- Fix setup error ([6f26a93](https://github.com/NiaOrg/NiaPy/commit/6f26a93703162726a949db5e2997e7c5a2ad0b59) by zStupan).
- Fix bash configuration in main workflow ([4f9108c](https://github.com/NiaOrg/NiaPy/commit/4f9108cebca729a8dd6d60c9569be29ea0846b14) by Grega Vrbančič).
- fixed linter error ([fe545db](https://github.com/NiaOrg/NiaPy/commit/fe545db33a31465bdefd0f3103cca2ef5c43f645) by zStupan).
- fixed Alpine2 test ([1bc80de](https://github.com/NiaOrg/NiaPy/commit/1bc80de124d7503d81f67c46ab55f54947a818c8) by zStupan).
- Fixed clonalg implementation ([d14257c](https://github.com/NiaOrg/NiaPy/commit/d14257ccb7868c7519ae72f8886d2e1722cc95e8) by zStupan).
- Fixed michalewicz references ([4e1324e](https://github.com/NiaOrg/NiaPy/commit/4e1324ed9988aa27999f5d8a86a29cb581a01981) by Francisco J. Solis).
- Fixed more typos in Python files ([5b38deb](https://github.com/NiaOrg/NiaPy/commit/5b38debe1f81788082153af59d2ce3a7c314eae4) by Francisco J. Solis).
- Fixed typos over comments on Python files ([3698516](https://github.com/NiaOrg/NiaPy/commit/3698516f1c46fc0e64e535ef5e87fce2f17e1351) by Francisco J. Solis).

## [2.0.0](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0) - 2021-12-27

<small>[Compare with 1.0.1](https://github.com/NiaOrg/NiaPy/compare/1.0.1...2.0.0)</small>

### Added

- Add badge for Fedora (#356) ([c707ed3](https://github.com/NiaOrg/NiaPy/commit/c707ed30a1f4011fd3e4d68f4e904022a8530d03) by firefly-cpp).
- Add test_loa.py ([393b495](https://github.com/NiaOrg/NiaPy/commit/393b49596aaca6ee56f179f31d82557feff45064) by AljoM).
- Added an algorithm ([8a323c0](https://github.com/NiaOrg/NiaPy/commit/8a323c0255ff302d599a8ff80833bfd15c80a985) by AljoM).
- Added run_loa.py ([8788848](https://github.com/NiaOrg/NiaPy/commit/8788848cea21e5bf0b84007fc993f812405d9a56) by AljoM).
- Added loa.py ([2d7f1d4](https://github.com/NiaOrg/NiaPy/commit/2d7f1d4d8dd15c778b3a7a2c02be3851a6c7d892) by AljoM).
- Added missing test problems. ([e7323ce](https://github.com/NiaOrg/NiaPy/commit/e7323ce952d3a67059014f4e78796016c43ed0c9) by zStupan).
- Added CLONALG. ([95df86c](https://github.com/NiaOrg/NiaPy/commit/95df86c51d37dbb9401cfa420bdf6800d42b34e8) by zStupan).
- Add Python 3.10 tag (#336) ([ae8e112](https://github.com/NiaOrg/NiaPy/commit/ae8e1128bfe07034d6cf6f2c930a9f6e7d2443bc) by firefly-cpp).
- added Problems.md ([bf7a5df](https://github.com/NiaOrg/NiaPy/commit/bf7a5df3f5727c4eaaa95c68bf7161953ef7a229) by zStupan).
- added feature selection tutorial ([57965bf](https://github.com/NiaOrg/NiaPy/commit/57965bfcf6143fa28b09ff73e7613a1ab079995a) by zStupan).
- added missing algorithms to factory ([9306a5c](https://github.com/NiaOrg/NiaPy/commit/9306a5c456ee9006780cdae3be95b32a342b8ed8) by zStupan).
- Added flag to enable/disable swarming ([a6bdd5e](https://github.com/NiaOrg/NiaPy/commit/a6bdd5e4f3d2a7deec6042aff92dd2685f05f264) by zStupan).
- Added factory util functions. ([0a401cc](https://github.com/NiaOrg/NiaPy/commit/0a401ccb25bda64b09a398a969da66f15aaea6d5) by zStupan).
- added a more robust backwards compatible check for main thread ([4bcd79f](https://github.com/NiaOrg/NiaPy/commit/4bcd79f14edfe1eb4adc9bd3f7ed5b89554e62bf) by zStupan).
- Added BFOA example ([fed0b20](https://github.com/NiaOrg/NiaPy/commit/fed0b204a2244af86732ec18e56257ce40aea095) by zStupan).
- Added BFOA implementation ([0b5b6a8](https://github.com/NiaOrg/NiaPy/commit/0b5b6a8c18b711284d47668f5c5311213811eb02) by zStupan).
- Added mean skipping NaNs and infs ([ca02a4d](https://github.com/NiaOrg/NiaPy/commit/ca02a4dd70ae99d027695ba1069c133a95297c0b) by Francisco J. Solis-Munoz).
- Add workflow for publish to anaconda, setup.py fixes (#259) ([16532a5](https://github.com/NiaOrg/NiaPy/commit/16532a5ef66356b043ac8731e5d666e8aaf43f76) by Grega Vrbančič).
- Add python 3.8 (#250) ([1526826](https://github.com/NiaOrg/NiaPy/commit/15268263e2709a71df970c9529a3eeb2d6a78498) by Grega Vrbančič).
- Added fixes for BA algorithms. ([26e8367](https://github.com/NiaOrg/NiaPy/commit/26e83675a2ec4ee36472fe5221886787348bfe96) by Klemen@Haxor).
- Added fixes for flake ([336aafe](https://github.com/NiaOrg/NiaPy/commit/336aafe6aedc562a8a513b60d7c0e99123ef3b0e) by Klemen@Haxor).
- Added some fixes to the examples ([3998385](https://github.com/NiaOrg/NiaPy/commit/399838510dca1f4a13d5d16e224a9cb7c01afb95) by Klemen@Haxor).
- Added some fixes for BA algorithms ([556c136](https://github.com/NiaOrg/NiaPy/commit/556c136d896b04095552147d890bc307d0bb4964) by Klemen@Haxor).
- Added fixed exampels ([7e9cafd](https://github.com/NiaOrg/NiaPy/commit/7e9cafdf32ce59bdb9045f6ca8c751be695eff5c) by Klemen Berkovic).
- Added some fixes for non ASCII ([9374895](https://github.com/NiaOrg/NiaPy/commit/9374895ba562a157550382c8da7a7d5171ec2dad) by Klemen@Haxor).
- Added new algorithms and test for them ([505d250](https://github.com/NiaOrg/NiaPy/commit/505d250376e16397a5278ea271db0d88bccefd2c) by Klemen@Haxor).
- Added some igneing for flake ([1eafb9f](https://github.com/NiaOrg/NiaPy/commit/1eafb9fc1a37d1edff00282bf5290b3cd0fffb05) by Klemen@Haxor).
- Added fixes for ploting method of convegence graph ([20460fe](https://github.com/NiaOrg/NiaPy/commit/20460fecb8d585dad388a1c63a1cf58c7c269b5d) by Klemen@Haxor).
- Added new tests for tasks and added fix for conv plot ([e92dd26](https://github.com/NiaOrg/NiaPy/commit/e92dd266466ab98666bed62cb1f1b41b40d0df85) by Klemen@Haxor).
- Added new fixes for tests. ([d6c518f](https://github.com/NiaOrg/NiaPy/commit/d6c518f49271bad73958c78d00677500de08267a) by Klemen@Haxor).
- Added fixes for tests ([3c8bb50](https://github.com/NiaOrg/NiaPy/commit/3c8bb50f76320bdde9659d328149e06fb665ab41) by Klemen@Haxor).
- Added some fixes for flake ([ef0a038](https://github.com/NiaOrg/NiaPy/commit/ef0a038b1851bbee7f86e459151079a4e616e0a8) by Klemen@Haxor).
- Added fixed runing problems based on docstrings ([cd6a10b](https://github.com/NiaOrg/NiaPy/commit/cd6a10b16bbe5eb3fd2b83728c1cfc08ca170472) by Klemen@Haxor).
- Added new fixes for tests ([2d52403](https://github.com/NiaOrg/NiaPy/commit/2d52403b81b3f108c591d2557a6a10d386c36b0a) by Klemen@Haxor).
- Added updated examples ([a9e46f9](https://github.com/NiaOrg/NiaPy/commit/a9e46f99dd4ce787da01deccba534701e8450458) by Klemen@Haxor).
- Added missing examples for the algorithms ([26af264](https://github.com/NiaOrg/NiaPy/commit/26af2643303455646f773c6c239dc5566f22394c) by Klemen@Haxor).
- Added fixes for SCA algorithm for new interface ([90f6f09](https://github.com/NiaOrg/NiaPy/commit/90f6f09959c25fc0ea3ad5ac1428f2b2d813d233) by Klemen@Haxor).
- Added fixes for MKE algorithm for new interface ([0e6423b](https://github.com/NiaOrg/NiaPy/commit/0e6423b5b3ecb737679ce268774332ad5f15c361) by Klemen@Haxor).
- Added fixes for MFO algorihm for new interface ([22f9a0a](https://github.com/NiaOrg/NiaPy/commit/22f9a0a5a975c1ccd4d1bc6c2ed2a0d4eee0a6ae) by Klemen@Haxor).
- Added fixes for MBO algoirhm for new interface ([56c18b2](https://github.com/NiaOrg/NiaPy/commit/56c18b2f4c99fd3e4368f898ff89390ba5aa6451) by Klemen@Haxor).
- Added fixes for KH algorithm for the new interface ([6003347](https://github.com/NiaOrg/NiaPy/commit/600334789838c741196e9b796a1dcf8ef632fd47) by Klemen@Haxor).
- Added fixes for HS algorithm for new interface ([9a17f44](https://github.com/NiaOrg/NiaPy/commit/9a17f447e0d39e6939a6cde42fbd075ab4f08c8c) by Klemen@Haxor).
- Added fixes for GWO algorithm for new interface ([d3e20e8](https://github.com/NiaOrg/NiaPy/commit/d3e20e8d738e3c40931e146bd6554c1f661ee950) by Klemen@Haxor).
- Added fixes for GSO algorithm for new interface ([4c22207](https://github.com/NiaOrg/NiaPy/commit/4c22207b1cdec0758db14ed6eb8939a89ee5dfb4) by Klemen@Haxor).
- Added fixes for GSA algorithm for new interface ([e14408b](https://github.com/NiaOrg/NiaPy/commit/e14408bdd5080f4fbd09a115038f0247ddd681ee) by Klemen@Haxor).
- Added fixes for GA algorithm for new interface ([6fc51bc](https://github.com/NiaOrg/NiaPy/commit/6fc51bcd84bf4db3b6102bf5578e88b71620260f) by Klemen@Haxor).
- Added fixes for FWA algorihtm for new interface ([de680bb](https://github.com/NiaOrg/NiaPy/commit/de680bb7a29f569703d3d938cda5856213546c21) by Klemen@Haxor).
- Added fixes for FSS algorithm for the new interface ([8310e9e](https://github.com/NiaOrg/NiaPy/commit/8310e9ed926c78f1f4e83f6011de49fcc767ad3f) by Klemen@Haxor).
- Added fixes for FPA algorithm for the new interface ([0cb319b](https://github.com/NiaOrg/NiaPy/commit/0cb319bd7f6bb296c9599d9372c6a84edf6bf6aa) by Klemen@Haxor).
- Added fixes for FOA algorithm for the new interface ([7fb43b1](https://github.com/NiaOrg/NiaPy/commit/7fb43b1abaf942d90783bd652e3d7c44babd4c8c) by Klemen@Haxor).
- Added fixes for FA algorithm for the new interface ([b8c79aa](https://github.com/NiaOrg/NiaPy/commit/b8c79aa671931b3d9235f31de28670b9eaa0a553) by Klemen@Haxor).
- Added fixes for ES algorithms for the new interface ([fbb51ac](https://github.com/NiaOrg/NiaPy/commit/fbb51acd2b3deaa8e0c40499b5d6c5e8a44ddba1) by Klemen@Haxor).
- Added fixes for DE algorithms for the new interface ([2800e0c](https://github.com/NiaOrg/NiaPy/commit/2800e0c4ddc220ef04671025538cd50ce1f0fd3b) by Klemen@Haxor).
- Added fixes for CSO algorihm for the new interface ([483283c](https://github.com/NiaOrg/NiaPy/commit/483283c427257cebe25911e0173277efa5895b19) by Klemen@Haxor).
- Added fixes for CS algorithm for the new interface ([b642ed2](https://github.com/NiaOrg/NiaPy/commit/b642ed25e7aaa5984a24030ec308774728c5382b) by Klemen@Haxor).
- Added fixes for CRO algorihtm for the new interface ([114f9a7](https://github.com/NiaOrg/NiaPy/commit/114f9a7f943102c661d64a851898ac055018aff6) by Klemen@Haxor).
- Added fixes for CA algorithm for the new interface ([1444601](https://github.com/NiaOrg/NiaPy/commit/1444601bc30e7616646175740975129fa570ea5d) by Klemen@Haxor).
- Added fixes for BEA algorithm for new interface ([3adc417](https://github.com/NiaOrg/NiaPy/commit/3adc417f313475f7eba697ea2309d36816472d22) by Klemen@Haxor).
- Added fixes for BA algorithm for new interface ([97e5a14](https://github.com/NiaOrg/NiaPy/commit/97e5a14b807f25329a52e9f37169bf313c03de3c) by Klemen@Haxor).
- Added fixes for PSO algorihm and added new PSO algorithms to the framework ([e83f545](https://github.com/NiaOrg/NiaPy/commit/e83f5451e58f59ab6b5c91ca135e951c7a20d86b) by Klemen@Haxor).
- Added pylint to the makefile ([416d91a](https://github.com/NiaOrg/NiaPy/commit/416d91a25197dee0f2e588798523a3b1b32db5fd) by Klemen@Haxor).
- Added documentation to the benchmarks ([fcafc4f](https://github.com/NiaOrg/NiaPy/commit/fcafc4f58f6398bee4c234434c7ceb3d84066d16) by Klemen@Haxor).
- Added documentation to benchmarks ([e5f534c](https://github.com/NiaOrg/NiaPy/commit/e5f534c079504227edd90fd011dc9512f6f2a18b) by Klemen@Haxor).
- Added some fixes for test functions ([0988707](https://github.com/NiaOrg/NiaPy/commit/0988707cc01dc45d2980c0bb80643f8c48fc84ee) by Klemen@Haxor).
- Added documentation to the ackley funciton ([f9b2830](https://github.com/NiaOrg/NiaPy/commit/f9b283079a57678bd09321fcd184c92c674f9de9) by Klemen@Haxor).
- Added some fixes for alpine function ([03cea49](https://github.com/NiaOrg/NiaPy/commit/03cea4938a7817ebbb6536e1c8fa494323314f32) by Klemen@Haxor).
- Added fixes for ackley function ([6fae029](https://github.com/NiaOrg/NiaPy/commit/6fae029946987c49a63bfadaa75653f435f03e57) by Klemen@Haxor).
- Added fixes for benchmark ([0f2ede3](https://github.com/NiaOrg/NiaPy/commit/0f2ede3559c76547c5c88575433c0a7337cc50df) by Klemen@Haxor).
- Added fixes for utility for the task ([b64a370](https://github.com/NiaOrg/NiaPy/commit/b64a370a30b71603e3e7931566dc681691499899) by Klemen@Haxor).
- Added some fixes for arg parser ([a20be4a](https://github.com/NiaOrg/NiaPy/commit/a20be4a897a499d1204b334a0db3e6837b7d404d) by Klemen@Haxor).
- Added some fixes for runner test ([f2b9f8d](https://github.com/NiaOrg/NiaPy/commit/f2b9f8d90a3f1428cac5525265b559638f28420f) by Klemen@Haxor).
- Added import fix ([d1561c2](https://github.com/NiaOrg/NiaPy/commit/d1561c2f68b75109b8b06bbab245eb4c46a846a6) by Klemen@Haxor).
- Added firxes for utiliy test ([387bffb](https://github.com/NiaOrg/NiaPy/commit/387bffb208085fdd925dc6647a16d5a7f9bd9907) by Klemen@Haxor).
- Added fixes for buld ([e48f50a](https://github.com/NiaOrg/NiaPy/commit/e48f50a7bebef682fc1fc27797bf9ede06613b89) by Klemen@Haxor).
- Added some fixes for return ([a72cb7d](https://github.com/NiaOrg/NiaPy/commit/a72cb7d98f28eb9cbde2d100a6e867a7a23667e8) by Klemen@Haxor).
- Added fix for cyclic import ([5829e33](https://github.com/NiaOrg/NiaPy/commit/5829e33f79b93fa2093655b44e633923d774bf57) by Klemen@Haxor).
- Added fixes for SA algorithm for new interface ([97664c7](https://github.com/NiaOrg/NiaPy/commit/97664c7e76cd83a9d758431b6e185634578f5cb2) by Klemen@Haxor).
- Added fixes for NMM algorithm for new interface ([26910e7](https://github.com/NiaOrg/NiaPy/commit/26910e70188ce6317198c90f863000dc89d0fd41) by Klemen@Haxor).
- Added fixes for HC algorithm for new interface ([2641219](https://github.com/NiaOrg/NiaPy/commit/264121937c79bf7316a36fdab9d87ba1d19f8edf) by Klemen@Haxor).
- Added fixes for ASO algorithm for new interface ([1715bcd](https://github.com/NiaOrg/NiaPy/commit/1715bcd12393473c7da4358283eb495792e643b5) by Klemen@Haxor).
- Added new development algorithm ([fcad87d](https://github.com/NiaOrg/NiaPy/commit/fcad87daea504fe0d3418ac1ede9d3db284ca384) by Klemen@Haxor).
- Added development versions of two algorithms ([7e04413](https://github.com/NiaOrg/NiaPy/commit/7e044138aa204fd57734c5a4828c20543991eeb4) by Klemen@Haxor).
- Added fixes for jDE algorithm for new interface ([61e0bd5](https://github.com/NiaOrg/NiaPy/commit/61e0bd5c365ffe33846a815e23680d0f10ea1de7) by Klemen@Haxor).
- Added fixes for HDE algorithms for new interface ([0b75d5d](https://github.com/NiaOrg/NiaPy/commit/0b75d5d60fbad6d67bb2a1514371b814e19c3c3c) by Klemen@Haxor).
- Added fixes for HBA algorithm for new interface ([6fe0f24](https://github.com/NiaOrg/NiaPy/commit/6fe0f24c226785dbb1a454824d4eeb0a4be03aec) by Klemen@Haxor).
- Added development versions of algorithms to package ([9748819](https://github.com/NiaOrg/NiaPy/commit/9748819847725c9348b74ffc8b446e5185298166) by Klemen@Haxor).
- Added fixes for ABC algorithm for new interface ([9a6bdfd](https://github.com/NiaOrg/NiaPy/commit/9a6bdfdda83f79414379c3dc593a3217176eaa15) by Klemen@Haxor).
- Added some samll updates for error reporting and some other fixes ([194774e](https://github.com/NiaOrg/NiaPy/commit/194774e8b6560711cf1a44559add1681d154c054) by Klemen@Haxor).
- Added updated test case for algorithms ([74859ec](https://github.com/NiaOrg/NiaPy/commit/74859ec48f8f32d9441df463565ebcadf7c4bc52) by Klemen@Haxor).
- Added updated algorithm interface ([769da15](https://github.com/NiaOrg/NiaPy/commit/769da153f74d7ce164cd01b9a845d070d4e3988f) by Klemen@Haxor).
- add 3.8 python version to CI ([31014c2](https://github.com/NiaOrg/NiaPy/commit/31014c20d041f2c5ee665b8a31f656c30d57ec7f) by Grega Vrbančič).
- Added Cat Swarm Optimization algorithm (#216) ([a49e283](https://github.com/NiaOrg/NiaPy/commit/a49e283fb3346546f5e37a1eb64235e49b92d06a) by mihaelmika).
- added CS example in README ([428a1f2](https://github.com/NiaOrg/NiaPy/commit/428a1f239078df348eca50740369d1450faa2ff1) by firefly-cpp).
- Added fixes for fpa ([179f6e8](https://github.com/NiaOrg/NiaPy/commit/179f6e81f20c908637d791a0355c7185cbbe2713) by Klemen Berkovic).
- Added fix for python 2.7.15 ([10a48fb](https://github.com/NiaOrg/NiaPy/commit/10a48fb5908f55135c7851f8045a515768243cfc) by KlemenLapTop).
- Added new version of files with fixes. ([b520f7f](https://github.com/NiaOrg/NiaPy/commit/b520f7f9592dc28daec393d5daed2d30c3d5b88d) by KlemenLapTop).
- Added fixes for python2 ([590a330](https://github.com/NiaOrg/NiaPy/commit/590a33016da4cd0d92f64170f5167dd28cab5467) by KlemenLapTop).
- Added new version of file ([1e671df](https://github.com/NiaOrg/NiaPy/commit/1e671df861960d9c4e59c01209affa85046139d4) by Klemen Berkovic).
- Added fixes for pylint ([db47fd9](https://github.com/NiaOrg/NiaPy/commit/db47fd9653797615f6a63ef698234bff53ad47a8) by Klemen Berkovic).
- Added new version of flies ([4f93edf](https://github.com/NiaOrg/NiaPy/commit/4f93edf3ace976902f4fb348135811c21e12e497) by Klemen Berkovic).
- Added fixes ([e9aa5ef](https://github.com/NiaOrg/NiaPy/commit/e9aa5ef2d2ce16bcb663c69e2e10f47612964e4e) by KlemenLapTop).
- Added fixes for documentation, algorithms and tests ([7c82353](https://github.com/NiaOrg/NiaPy/commit/7c823530c9649da9266c5fff19c2c75292c3776f) by Klemen Berkovic).
- Added new version of files ([40644e8](https://github.com/NiaOrg/NiaPy/commit/40644e88c789057fbd651ef85ee5ff58249deae7) by KlemenLapTop).
- Added new versions of files. ([71efc4f](https://github.com/NiaOrg/NiaPy/commit/71efc4f78efce7a1837c30344edd3fc06410f345) by Klemen Berkovic).
- Added new version of files. ([041b18f](https://github.com/NiaOrg/NiaPy/commit/041b18f021ef244223790d30927012c4603ce1a2) by Klemen Berkovic).
- Added new version of file. ([2822e07](https://github.com/NiaOrg/NiaPy/commit/2822e07f76ac98e67d656aa944db8088abd64007) by Klemen Berkovic).
- Added fixes for ABC algorithm. ([fa792b6](https://github.com/NiaOrg/NiaPy/commit/fa792b62618955767daa23d8fb5db3bebda08ecb) by Klemen Berkovic).
- Added documentation fixes and new fixes for new population initialization. ([bfee01b](https://github.com/NiaOrg/NiaPy/commit/bfee01beef0e5330153115e6d870a57fdb4377c3) by KlemenLapTop).
- Added new documentation and fixes for new interaface used. ([043616b](https://github.com/NiaOrg/NiaPy/commit/043616b8f235b032336bbb1a0cff1d940c5ed810) by KlemenLapTop).
- Added new doumentation strigs and some fixes ([92aa1b4](https://github.com/NiaOrg/NiaPy/commit/92aa1b4a2f1cf52280f874c72f3ab7414936d3de) by KlemenLapTop).
- Added new fixes and documentation ([75f5f51](https://github.com/NiaOrg/NiaPy/commit/75f5f516b2a78d52a1a9f89ae55772bf5a6bf1be) by Klemen Berkovic).
- Added new documentation strings ([094f7e3](https://github.com/NiaOrg/NiaPy/commit/094f7e377ca8f03dfacc584ffcacdbc453df2762) by KlemenLapTop).
- Added documentations ([b4fdf79](https://github.com/NiaOrg/NiaPy/commit/b4fdf79eb7f8416799992764cbfdb7d5a69f589d) by Klemen Berkovic).
- Added new documentation fixes ([bc07a15](https://github.com/NiaOrg/NiaPy/commit/bc07a15d847f1f047dc5c00d3d3576cfd11b8582) by KlemenLapTop).
- Added new docoumentation and some fixes to algorithms ([0b649bc](https://github.com/NiaOrg/NiaPy/commit/0b649bc4a7ad0d21db2a5fb2b971f84c5c9e3680) by Klemen Berkovic).
- Added fixes for new Algorithm interface ([fa78942](https://github.com/NiaOrg/NiaPy/commit/fa78942d3e6ee2c8faf6cd8352fa7d43dd88c8de) by KlemenLapTop).
- Added fixes for new interface with genrator ([02f6ef1](https://github.com/NiaOrg/NiaPy/commit/02f6ef103c8db6db2c3e4de97b2161d6a28a9b60) by KlemenLapTop).
- Added fixes for new interface ([f70b0ea](https://github.com/NiaOrg/NiaPy/commit/f70b0ea047357f0d8830f56f2854fb5059be38e7) by KlemenLapTop).
- Added fixes to main interfaces so now we use generator ([2201eb3](https://github.com/NiaOrg/NiaPy/commit/2201eb374ef1a9ec8997c08fc971692900387ae2) by KlemenLapTop).
- Added fixes for yiealding and population initialization ([3c759ed](https://github.com/NiaOrg/NiaPy/commit/3c759ed26d1a849c3675cc37afd834b91d1cf825) by KlemenLapTop).
- Added fix for maximization ([468e040](https://github.com/NiaOrg/NiaPy/commit/468e0407685d1a0bf5d529cab41654629dea252a) by KlemenLapTop).
- Added some fixes ([709fca0](https://github.com/NiaOrg/NiaPy/commit/709fca0cdd170db451685139f4e5aa726a66877a) by Klemen_HomeHome_Home).
- Added fix based on tests ([a0befa8](https://github.com/NiaOrg/NiaPy/commit/a0befa83fb2ce426f27ba39916cce9b5a5802aa9) by Klemen_HomeHome_Home).
- Added new alogithm ([1257d52](https://github.com/NiaOrg/NiaPy/commit/1257d52219afe2fee4c122e85f48b3c3cb58c609) by Klemen Berkovic).
- Added pylint fixes ([fe2a83b](https://github.com/NiaOrg/NiaPy/commit/fe2a83b697736568a32d4c4a813254e0bc4edd23) by Klemen).
- Added new task and fix of parameters for DE algorith ([7897e7b](https://github.com/NiaOrg/NiaPy/commit/7897e7bc4ff7fe7c27a5431280390707af4ce4c6) by Klemen Berkovic).
- Added missing files ([d1d2c74](https://github.com/NiaOrg/NiaPy/commit/d1d2c745aeeb09f9329b9e3f219235970c15c4fa) by Klemen Berkovic).
- Added fixes for some algoritms ([64357ae](https://github.com/NiaOrg/NiaPy/commit/64357ae450ee2659d353a503e8438aeed81c07eb) by Klemen Berkovic).
- add scandir dev dependency (#176) ([e2b9f76](https://github.com/NiaOrg/NiaPy/commit/e2b9f76059b1aa408274c552519d5943bdf9fa6c) by Grega Vrbančič).
- Added pydocstyle fixes ([f8c2da9](https://github.com/NiaOrg/NiaPy/commit/f8c2da93fb69388f2e01111618272b4c30a53a81) by Klemen).
- Added missing space between operator ([224b2c4](https://github.com/NiaOrg/NiaPy/commit/224b2c48d6093981dae3290cf817a7e0a65b1f3d) by Klemen).
- Added new fixses for pylint ([038d95e](https://github.com/NiaOrg/NiaPy/commit/038d95ed5f6aee10a66003d237620185912b695f) by Klemen).
- Added small fixes for pycodestyle ([fc7ba6c](https://github.com/NiaOrg/NiaPy/commit/fc7ba6c48ae1c8de18193d315d8b45e4d6e291ed) by Klemen).
- Added fixes for pylint errors and warnings ([63569ae](https://github.com/NiaOrg/NiaPy/commit/63569ae90d9b44357fafdc20a666a973ab5d210f) by Klemen).
- Added fixes for new algorithms ([f98d68d](https://github.com/NiaOrg/NiaPy/commit/f98d68dd0efd8978db635abcbf2dc2ddca8cbc35) by Klemen).
- Added CS algorithm and test for this algorithm ([c16ad16](https://github.com/NiaOrg/NiaPy/commit/c16ad16110ec981b0ba0b315c2caf6e13e29f33c) by Klemen Berkovic).
- Added new CRO algorithm with tests for this algorithm ([5c5a885](https://github.com/NiaOrg/NiaPy/commit/5c5a885267cfe6664fd9a8d3ca51199a0a5c665b) by Klemen Berkovic).
- Added iterations counter to some of the algorithms ([08dfff6](https://github.com/NiaOrg/NiaPy/commit/08dfff60d9c4fe7d68e9d431f6ff9358e7781442) by Klemen).
- Added fixes for stopping conditions ([c7ee5be](https://github.com/NiaOrg/NiaPy/commit/c7ee5be49be552f528c6e7a7ce46c55e425c1215) by Klemen).
- Added stopping conditions ([6fc77f9](https://github.com/NiaOrg/NiaPy/commit/6fc77f9597762ebeac51d9274c10bda712768b3e) by Klemen).
- added package ([26f6196](https://github.com/NiaOrg/NiaPy/commit/26f61962747a24e2a81efdecc8deb5fc5aa928bf) by firefly-cpp).
- added mfo to readme ([a05c979](https://github.com/NiaOrg/NiaPy/commit/a05c9799ac4ce3fb2ff0f0893f2bf7087977f536) by kivancguckiran).
- added moth flame optimizer ([8cd6586](https://github.com/NiaOrg/NiaPy/commit/8cd6586a24630cd206fe73b8984edc2589abfa3e) by kivancguckiran).
- Add conda recipe ([27d19af](https://github.com/NiaOrg/NiaPy/commit/27d19af26186be27ba0fb09059e210e13fb3dd1b) by GregaVrbancic).
- Added new tests ([0e36e41](https://github.com/NiaOrg/NiaPy/commit/0e36e41abc49a37fa6cece5895cb714a86c5e537) by Klemen).
- Added python 3.7 environment to build systems ([cd372af](https://github.com/NiaOrg/NiaPy/commit/cd372afa940ce162cb7245e6ca3de646c5a6b435) by Klemen).
- Added dependencie for python environment ([887ee7b](https://github.com/NiaOrg/NiaPy/commit/887ee7b53cff07537cc52665cf00544dbe162f3c) by Klemen).
- Added dependecies ([376620f](https://github.com/NiaOrg/NiaPy/commit/376620ff105262568d4847f30d821b0a27384098) by Klemen).
- Added fixes for algorithms and added new tests ([56eba2a](https://github.com/NiaOrg/NiaPy/commit/56eba2a11d0249f9080334d0a9b63a27f0e8de67) by Klemen).
- Added authos for new algorithms and some algorithm fixes ([464efad](https://github.com/NiaOrg/NiaPy/commit/464efad069820d245a453c58fd871eadfff0c504) by Klemen).
- Added new interfaces for scaling the task ([fcc03ac](https://github.com/NiaOrg/NiaPy/commit/fcc03ac9036ea2773f5dadab5766a41dd8f2dcef) by Klemen).
- Added fixes for algorithms and new implementations of new algorithms ([feaf5bf](https://github.com/NiaOrg/NiaPy/commit/feaf5bfc4c29eb45894057f4d208cc0e65551640) by Klemen).
- Added new test cases ([a0ad8da](https://github.com/NiaOrg/NiaPy/commit/a0ad8da5e48595a8fcb39c61ea2c08e0298f244f) by Klemen).
- Added tests ([6f7b8fa](https://github.com/NiaOrg/NiaPy/commit/6f7b8fa80db5a76f5e9882e7cc10b529c96c3994) by Klemen).
- Added multiple seed option ([fc29c13](https://github.com/NiaOrg/NiaPy/commit/fc29c1301b534a11c182f366ae7076e20a4d1b38) by Klemen).
- Added implementation of hybrid algorithm ([35745e3](https://github.com/NiaOrg/NiaPy/commit/35745e35e84004179346c72c988171c1ffd7d30b) by Klemen).
- Added names of benchmarks ([16e0f40](https://github.com/NiaOrg/NiaPy/commit/16e0f400b5a0134edc7bde77566c7fe38092ed3a) by Klemen).
- Added fix for version testing ([079ca9b](https://github.com/NiaOrg/NiaPy/commit/079ca9bab6129b0074258962ad9db666f4b0efd9) by Klemen).
- Added new benchmark functions and added fixes ([774c9a8](https://github.com/NiaOrg/NiaPy/commit/774c9a8f423ef8e73f075195486e6c1255f66f7e) by Klemen).
- Added new Hybrid algorithms ([b6c50ed](https://github.com/NiaOrg/NiaPy/commit/b6c50edb526cfc37663f43e56f1599e2df28c876) by Klemen).
- Added fixes for new location of argparser ([2008541](https://github.com/NiaOrg/NiaPy/commit/2008541853a88ace0ff40da752f84230f3ee82c1) by Klemen).
- Added interface static method for getting name ([e5ff6e6](https://github.com/NiaOrg/NiaPy/commit/e5ff6e6e72a18f499dda8d57fcbb1b0f1e5b895e) by Klemen).
- Added algorithm fix and fix cli parser ([eb14da1](https://github.com/NiaOrg/NiaPy/commit/eb14da1bf6464cf02533b56f642dc2456c177cf6) by Klemen).
- Added CEC2014 and CEC2015 competitions ([89b952e](https://github.com/NiaOrg/NiaPy/commit/89b952e5674bd4c19ac71a8671d57ced5837ab32) by Klemen).
- added test algorithm ([f327d79](https://github.com/NiaOrg/NiaPy/commit/f327d79ed13c5003d7abffa40aefb7f1b5323219) by Klemen).
- Added cec14 data and test functions ([8a80036](https://github.com/NiaOrg/NiaPy/commit/8a80036957c7b80ceaa833ad45a3677a8c9d8627) by Klemen).
- Added full implementation of CMA-ES ([c6f3dcc](https://github.com/NiaOrg/NiaPy/commit/c6f3dcc11888d94cb9f1b58c2ee8567b7b9a61f4) by Klemen).
- Added CMA-ES algorithm ([62b33b5](https://github.com/NiaOrg/NiaPy/commit/62b33b59dd15f78aec3871b20a7a4b6c277ac43d) by Klemen).
- Added run example for simulated annealing ([e7e6888](https://github.com/NiaOrg/NiaPy/commit/e7e68880c3d929a76711370e3490eb9b04b8d90e) by Klemen).
- add docs dependency ([5078413](https://github.com/NiaOrg/NiaPy/commit/5078413d5e0d324b0db9a985c5db5d1d35830891) by GregaVrbancic).
- add missing dependences in Pipfile. add documentation section in the docs. add other algorithms packackage to the documentation ([753636d](https://github.com/NiaOrg/NiaPy/commit/753636db504df615c2c1d9285f9af035115de4fa) by GregaVrbancic).
- Added new ASO algorithm and added fix for FA algorithm ([78ccfd0](https://github.com/NiaOrg/NiaPy/commit/78ccfd046ed873de5f41f05db70bc68e643eae23) by Klemen).
- Added dependencies for coverage ([d3e9181](https://github.com/NiaOrg/NiaPy/commit/d3e91818ed5c80ef6f3ff2c0e1ad96c22be85602) by Klemen).
- added coverage dependencies ([4297bfd](https://github.com/NiaOrg/NiaPy/commit/4297bfd1b015c51bfd654846e7728718fa9e824c) by Klemen).
- Added Gravitational search algorithm ([88821a2](https://github.com/NiaOrg/NiaPy/commit/88821a28b5407aebe1a55517b629576c00d3c3c8) by Klemen).
- Added new examples. ([3706b6b](https://github.com/NiaOrg/NiaPy/commit/3706b6bfb6e88e534782f166e96959f1d1254ce0) by Klemen).
- Added fixses for ES1p1 algorithm for python2 ([d087755](https://github.com/NiaOrg/NiaPy/commit/d0877559fca014ffd41dff4e671a73e9e6494c5e) by Klemen).
- Added new dependencies and some Makefile fixes ([6e20425](https://github.com/NiaOrg/NiaPy/commit/6e204253d42f3660424b4dd001b1752ad6fb1c68) by Klemen).
- Added new tests and code style fix ([93f4cfe](https://github.com/NiaOrg/NiaPy/commit/93f4cfe474351a06ce530dc909a5b49b0bf7db34) by Klemen).
- Added jde with population reduction ([6c0a21f](https://github.com/NiaOrg/NiaPy/commit/6c0a21f3c65790e43da3cf531bfe299bc75f9947) by Flyzoor).
- Added implementation of MTSv1 algorithm ([3c9295a](https://github.com/NiaOrg/NiaPy/commit/3c9295a32d7753ae02c4bb4352687de9baf2b3a8) by Klemen).
- added to list of Contributors ([efdc701](https://github.com/NiaOrg/NiaPy/commit/efdc7015be8e5b005a38195b91863e903bbc196a) by Flyzoor).
- added IHC and SA algorithms ([f1d780d](https://github.com/NiaOrg/NiaPy/commit/f1d780deea83535de0fc3729551089cb4e18a78d) by Flyzoor).
- Added hillclimb and simulated anealing ([bfcc001](https://github.com/NiaOrg/NiaPy/commit/bfcc001a8e2ef5c348d2c91f3ee74721c0c5e97a) by jan.popic).
- Added MTS algorithm ([f25d3c3](https://github.com/NiaOrg/NiaPy/commit/f25d3c3cc50b5a16d25e34d2fd440fa9cadd5bc1) by Klemen).
- Added new NMM algorithm ([bbdb2e2](https://github.com/NiaOrg/NiaPy/commit/bbdb2e2276d823b7dafaffb96ff9fe0fd62e9137) by Klemen).
- Added new tests, fixes for pylint and fixes for algorithms ([b444b9f](https://github.com/NiaOrg/NiaPy/commit/b444b9fea9127e595e7206f97e3a9dee1ae47803) by Klemen).
- Added new dymFWA algorithm ([cfb739b](https://github.com/NiaOrg/NiaPy/commit/cfb739bd5247aa14fb6de7bc00061fbdbc89635e) by Klemen).
- Added new algorithm FWA and EFWA ([5413454](https://github.com/NiaOrg/NiaPy/commit/5413454623221f3cae325b1c7e66dd53c5fc09f7) by Klemen).
- Added matlab code implementation for KH algorithm ([414d523](https://github.com/NiaOrg/NiaPy/commit/414d523ce5a0b9c0db1f9aaa889c64b1ae209dd6) by Klemen).
- Added new fixes and implementation from matlab. ([f60645b](https://github.com/NiaOrg/NiaPy/commit/f60645b48fac85ed977b5b5a99fb186b8683a075) by Klemen).
- Added random generators to Algorithm ([65c200f](https://github.com/NiaOrg/NiaPy/commit/65c200f1ec416d00771e62694fb6443d2b1e73eb) by Klemen).
- Added Krill herd alogrithm ([9a088ff](https://github.com/NiaOrg/NiaPy/commit/9a088ffba4e10b706d22cb2021f3abf5cfe0dca6) by Klemen).
- Added option for maxsimization of objective function ([1b0ef65](https://github.com/NiaOrg/NiaPy/commit/1b0ef65d4b9aa3212d2107884b4af182087cede0) by Klemen).
- Added new  examples in benchmark functions ([78a604e](https://github.com/NiaOrg/NiaPy/commit/78a604ee3ad4936c35b244e6684af14e96077989) by Klemen).
- Added new test function and tests for them ([20a8a00](https://github.com/NiaOrg/NiaPy/commit/20a8a008082d9748734108af6f5144a08bfca616) by Klemen).
- Added some new selection operators for GA ([8d9d998](https://github.com/NiaOrg/NiaPy/commit/8d9d9982bd64933a8167d821dc2d8aec95ed8c7d) by Klemen).
- Added new test funcitons ([54d3185](https://github.com/NiaOrg/NiaPy/commit/54d3185941b30caf5d20842d79f80d6aa7b39a41) by Klemen).
- Added Glowworm Swarm Optimization algorithm with fixes ([4a80bcd](https://github.com/NiaOrg/NiaPy/commit/4a80bcd18bfcf74d0befb4692172d22a27df8146) by Klemen).
- Added new algorinh SCA and added some fixes for tests ([3439628](https://github.com/NiaOrg/NiaPy/commit/3439628e300f72c3f5c8fba3ceee33a26f875910) by Klemen).
- Added new class for population idividual ([7fe2385](https://github.com/NiaOrg/NiaPy/commit/7fe2385f1f6d7e9cacdd933843a622f9285e3457) by Klemen).
- Added Evolution Strategy algorith ([0076a37](https://github.com/NiaOrg/NiaPy/commit/0076a37469918088b3ac06622170a32d46f9b41f) by Klemen).
- Added new task for ploting and printing solutions of the algorithm run ([c305277](https://github.com/NiaOrg/NiaPy/commit/c305277ff4df90cc5541250abc9f6422d4beb247) by Klemen).
- Added MKEv3 algorithm and new tests ([45ed378](https://github.com/NiaOrg/NiaPy/commit/45ed3782017769ed6fb6234055ebfe9607324c53) by Klemen).
- added some mkev3 implementaation ([3c3bcb5](https://github.com/NiaOrg/NiaPy/commit/3c3bcb55fb2c1b8075ea973951978595b2910745) by Klemen).
- Added new algorithm ([9b38024](https://github.com/NiaOrg/NiaPy/commit/9b380244f3a3a7586f88d0b535a234246bc478e2) by Klemen).
- Added new mutation stategy for DE algorithm. ([da61277](https://github.com/NiaOrg/NiaPy/commit/da61277bc64ed50c4fc8e222318bf0fc62886251) by Klemen).
- Added new interface implementation ([dfa20de](https://github.com/NiaOrg/NiaPy/commit/dfa20de2584e100d99fbe75bca466e5857577b48) by Klemen).
- Added Algorithm implementation to ArtificialBeeColonyAlgorithm and test fixes ([4da4f79](https://github.com/NiaOrg/NiaPy/commit/4da4f791a1b39996782c8b2c2d530f4ec2dd7867) by Klemen).
- Added pylint disable settings ([7787e53](https://github.com/NiaOrg/NiaPy/commit/7787e5395068b8ea779ff238f6b2243737841b3b) by Klemen).
- Added new benchmark functions and test for new benchmark functions ([4298ef7](https://github.com/NiaOrg/NiaPy/commit/4298ef786936bd758456232b52dae8b096540d1a) by Klemen).
- Added new alogorithms to algorithm factory ([bb88610](https://github.com/NiaOrg/NiaPy/commit/bb88610cd14658030fe949df6b68ae48aac1be9d) by Klemen).
- Added new algorih with run example and tests for the algorithm ([8ccb4ef](https://github.com/NiaOrg/NiaPy/commit/8ccb4ef1eb6599da542f1f5622e0ac0c8802989f) by Klemen).
- Added camel algorithm with run example and tests for the algorithm ([5aefddd](https://github.com/NiaOrg/NiaPy/commit/5aefdddad5858bc2a7c8aa34ed516ceb9827fa82) by Klemen).
- Added new algoritm interface, added new test class and added new commiters ([fc8b5a1](https://github.com/NiaOrg/NiaPy/commit/fc8b5a11ff48213a67421009e92f59d86dfcd4d8) by Klemen).
- Added visualization for run_fa.py ([3c55ba9](https://github.com/NiaOrg/NiaPy/commit/3c55ba9f6cf7fda8c87127aab92fafd2dba591b6) by rhododendrom).

### Fixed

- Fixed flake8 versions ([85f1531](https://github.com/NiaOrg/NiaPy/commit/85f1531dfc4f2816ff5d418bf85febb0b8fe2e0b) by zStupan).
- Fix error loa.py ([ef77b5e](https://github.com/NiaOrg/NiaPy/commit/ef77b5e62cb867db910dc0695a0ca0711876b791) by AljoM).
- Fixed bug ([4e9afb4](https://github.com/NiaOrg/NiaPy/commit/4e9afb4a601303482a2296d5943fb0058f8a1934) by zStupan).
- Fixed csendes function. ([8b0c2d8](https://github.com/NiaOrg/NiaPy/commit/8b0c2d8ff16b1c9243424282c60f52c43a790974) by zStupan).
- fixed docs ([cb40a46](https://github.com/NiaOrg/NiaPy/commit/cb40a460d88c11981f6a0346c84be7170292b8c8) by zStupan).
- fixed maximization ([ba3d8aa](https://github.com/NiaOrg/NiaPy/commit/ba3d8aaf567a3e7333aa8b072748ae39d6516e20) by zStupan).
- Fixed Maximization (#329) ([a8efe76](https://github.com/NiaOrg/NiaPy/commit/a8efe76bbab1293d2d2876262acd29290fdd97b7) by zStupan).
- Fix typo in jade.py (#324) ([616b4eb](https://github.com/NiaOrg/NiaPy/commit/616b4eb0b45b9e429088157d3ea823e19f86e888) by Ikko Ashimine). Co-authored-by: Grega Vrbančič <grega.vrbancic@gmail.com>
- Fix detection of two digit Python version ([da2924f](https://github.com/NiaOrg/NiaPy/commit/da2924f57a88dd1e13e882eae23d82f2afa024a1) by Tomas Hrnciar).
- Fixed import error. ([09a6e7f](https://github.com/NiaOrg/NiaPy/commit/09a6e7f9c1d55788864bf962fc08ce596d000862) by zStupan).
- fixed linter errors ([bd75cf6](https://github.com/NiaOrg/NiaPy/commit/bd75cf656d66cf34a1825bcde3d908298800dfb7) by zStupan).
- fixed imports ([ff1317a](https://github.com/NiaOrg/NiaPy/commit/ff1317a832a3da34ab9cc9e89e7d9f217295f745) by zStupan).
- fixed error in _is_main_process_or_thread ([9f086db](https://github.com/NiaOrg/NiaPy/commit/9f086db4b37d6776b7496a0857da20412e9aed2b) by zStupan).
- fixed linting error ([716bace](https://github.com/NiaOrg/NiaPy/commit/716baceb6b88222d02f1a853a076d4671955f3cd) by zStupan).
- fixed run method ([1613f5e](https://github.com/NiaOrg/NiaPy/commit/1613f5ea883ef952907def626814f98dd30236b0) by zStupan).
- Fix flake8 Linting ([75f4029](https://github.com/NiaOrg/NiaPy/commit/75f40298b8506a276ed96918f8e4502ffb67392d) by Francisco J. Solis).
- Fixed ASO warnings ([7dc6d55](https://github.com/NiaOrg/NiaPy/commit/7dc6d55d0674c100a4aa0bc054264e65410dc1bd) by Francisco J. Solis).
- Fixed JADE algorithm ([c31a243](https://github.com/NiaOrg/NiaPy/commit/c31a243a5aa1e6b570ca49827e0d3b9733caa87e) by Francisco J. Solis).
- Fixed FA warnings ([e5c753f](https://github.com/NiaOrg/NiaPy/commit/e5c753fc496e5cd9da0f8023cf393e69a0349881) by Francisco J. Solis).
- Fixed ES warnings ([00aa68b](https://github.com/NiaOrg/NiaPy/commit/00aa68b7e251448c7c8bbe174fcf9ea3c047d020) by Francisco J. Solis).
- Fixed bug in Algorithm.runYield (#295) ([fed55ba](https://github.com/NiaOrg/NiaPy/commit/fed55bacb48e94351cdc7feca168e986beb575e9) by zStupan).
- Fixed BFOA implementation ([1bd84b9](https://github.com/NiaOrg/NiaPy/commit/1bd84b9517fb0993a030bd654a531936c06da752) by zStupan).
- Fixed spelling mistake in BFOA test ([194117d](https://github.com/NiaOrg/NiaPy/commit/194117dc3d9c61bcdd0dcac262a430ff2cc4eaf0) by zStupan).
- Fixed bug in AlgorithmTestCase.test_algorithm_run method where test would fail if nGEN or nFES were provided as arguments ([cffd57e](https://github.com/NiaOrg/NiaPy/commit/cffd57e8f331ffeb7b00c3cc63493f9aca0c7706) by zStupan).
- fix dependecy problems ([29440ba](https://github.com/NiaOrg/NiaPy/commit/29440baf26655d002a3b8877d3c6d7b0b9376c0a) by Grega Vrbančič).
- Fixed some LaTeX formulas (#279) ([d362d8c](https://github.com/NiaOrg/NiaPy/commit/d362d8cb051fc69b9a199cfba7f754c370c1006a) by sisco0).
- Fixed some latex related errors ([e929187](https://github.com/NiaOrg/NiaPy/commit/e92918779221b1f61728178d04b3f85a87d2687e) by Francisco J. Solis-Munoz).
- Fixing issues related to tests at infinity benchmark and NPAging DE. (#267) ([cea3b5f](https://github.com/NiaOrg/NiaPy/commit/cea3b5f1917a60cc39b4ac5552e58524a53dbe97) by sisco0).
- Fixing proportional function for ANpDETestCase ([365c24e](https://github.com/NiaOrg/NiaPy/commit/365c24e47bc52260c42f0e0b619f29b13a443996) by Francisco J. Solis-Munoz).
- Fix setup.py io ([b53a41f](https://github.com/NiaOrg/NiaPy/commit/b53a41f168b35a867a2569f7ad3e9856e1922c62) by Grega Vrbančič).
- Fix encoding issue ([cc4ce62](https://github.com/NiaOrg/NiaPy/commit/cc4ce627ca5881560569b2108c609560dbe62878) by Grega Vrbančič).
- Fix build_description, update README.rst ([d9be406](https://github.com/NiaOrg/NiaPy/commit/d9be406dd0e35016d9dbc475b5ba7bf4190122c9) by Grega Vrbančič).
- Fix ([0c877b3](https://github.com/NiaOrg/NiaPy/commit/0c877b3d818dde8673f5abaff7df752c18fcf2bb) by Grega Vrbančič).
- Fix typo ([1c81db5](https://github.com/NiaOrg/NiaPy/commit/1c81db55f0afa7993bd0b7ff6d1aa03f7279ef0b) by Grega Vrbančič).
- Fix runner exports (#254) ([fbcd30b](https://github.com/NiaOrg/NiaPy/commit/fbcd30b9f10e0c9d3378b0cc3db339e31e743ffb) by Grega Vrbančič).
- Fix GWO maximization ([19a69bb](https://github.com/NiaOrg/NiaPy/commit/19a69bb5e39db9d6a853ac34544734dbc1043b21) by Grega Vrbančič).
- Fix docs styles ([70589cc](https://github.com/NiaOrg/NiaPy/commit/70589cc2139d8ee75af6192940ccee3566a52665) by Grega Vrbančič).
- Fix algorithm utility to work with python2 and add tests ([b69dda7](https://github.com/NiaOrg/NiaPy/commit/b69dda740b5be4c7b239028d18ca79ac3dc4a869) by Grega Vrbančič).
- Fix for python 2.7 ([40ab52f](https://github.com/NiaOrg/NiaPy/commit/40ab52f8e3421bbab54a70039ca7e45e81793afb) by Klemen@Haxor).
- Fix unpacking issue ([a93dbeb](https://github.com/NiaOrg/NiaPy/commit/a93dbeb25971c7e5c260791f775ebdea74a7af64) by Grega Vrbančič).
- Fix python2 benchmark instance check ([089ebf7](https://github.com/NiaOrg/NiaPy/commit/089ebf73bccf9c20f0b158f7a7c243fe39f00ca2) by Grega Vrbančič).
- Fix issue with syntax error for python 2.7, add compatibility layer for queue ([d241fe9](https://github.com/NiaOrg/NiaPy/commit/d241fe99f5eeaaa2be8898310252a4f9412873ad) by Grega Vrbančič).
- Fix publish workflow (#236) ([71dfdfb](https://github.com/NiaOrg/NiaPy/commit/71dfdfbd00a4f9bdcead3d7ee243d60e545370c7) by Grega Vrbančič).
- Fix pypi README (#235) ([fa49027](https://github.com/NiaOrg/NiaPy/commit/fa490270df57827b74acd05305c9ceefb071dda8) by Grega Vrbančič).
- Fix bump2version (#234) ([ba42770](https://github.com/NiaOrg/NiaPy/commit/ba427700c17742a9930a721dcaacebcd9a8ec118) by Grega Vrbančič).
- Fix bump2version configuration ([6c73cbc](https://github.com/NiaOrg/NiaPy/commit/6c73cbcfda11539f2bc588793f8d32145ac92a55) by Grega Vrbančič).
- Fix for MTS algorihm for new interface ([d987ec9](https://github.com/NiaOrg/NiaPy/commit/d987ec90565382187e2fcce2f79b81caa69299c1) by Klemen@Haxor).
- Fixes comments in runner.py (#225) ([749dcdb](https://github.com/NiaOrg/NiaPy/commit/749dcdbdc8e08b1bc21ee68d6ac9091eab410f8b) by Grega Vrbančič). Related issues/PRs: [#211](https://github.com/NiaOrg/NiaPy/issues/211), [#211](https://github.com/NiaOrg/NiaPy/issues/211)
- fix comment. replace mutation and crossover with uniform one. (#223) ([ac3fd06](https://github.com/NiaOrg/NiaPy/commit/ac3fd06327018bffa3d1723fe80110d376372939) by Grega Vrbančič).
- fix runner nRuns issue (#222) ([aa984fa](https://github.com/NiaOrg/NiaPy/commit/aa984faf14774a93236c7ef6dd52f9b10d25038c) by Grega Vrbančič).
- Fixed unused import. ([5b1db5e](https://github.com/NiaOrg/NiaPy/commit/5b1db5e5f68512ad0414d4f165f131471fe22ffd) by RokPot).
- fix setup.py ([2999557](https://github.com/NiaOrg/NiaPy/commit/29995577608eeb48a4dd0d1becbfe81a014625a3) by Grega Vrbančič).
- fixed example ([0588f22](https://github.com/NiaOrg/NiaPy/commit/0588f228691a6ae32450319076abb1b1d08d8326) by firefly-cpp).
- Fixes (#203) ([a40ac08](https://github.com/NiaOrg/NiaPy/commit/a40ac08a4c06a13019ec5e39cc137461884928b0) by Klemen).
- fix pyup config ([fc300f0](https://github.com/NiaOrg/NiaPy/commit/fc300f05bd68cd800573afd6f96e6e0399fa6103) by Grega Vrbančič).
- fixed test and replaced todo ([d635cca](https://github.com/NiaOrg/NiaPy/commit/d635cca702578e3eaa462bbbd43d93b86613bf3b) by Luka).
- Fixes ([871bc4e](https://github.com/NiaOrg/NiaPy/commit/871bc4eec4fb036ac5009080a7ba4bf5b1e0347b) by KlemenLapTop).
- fix contributors table ([fd4ba4b](https://github.com/NiaOrg/NiaPy/commit/fd4ba4b85d512fbe29a900da7e08c4cd58a35aaf) by Grega Vrbančič).
- Fixed some DE algorithms ([522b191](https://github.com/NiaOrg/NiaPy/commit/522b19176ef2c0986bdcc8da15126d6283d6b722) by Klemen Berkovic).
- Fix for pylint for python 3.7 ([fb8339f](https://github.com/NiaOrg/NiaPy/commit/fb8339fa6a7dec336ae025cf5fdfd698d43e4d21) by Klemen).
- Fixes for pydocstyle ([7cc574e](https://github.com/NiaOrg/NiaPy/commit/7cc574e4e1438e52f46ab767c81c252e719d0d36) by Klemen).
- Fixes for pylint ([d308ec7](https://github.com/NiaOrg/NiaPy/commit/d308ec7e1dbb5039c1639fe61948b55891aaa539) by Klemen).
- fix scrutinizer python version ([22a09b2](https://github.com/NiaOrg/NiaPy/commit/22a09b2f4cfeedb4082b71cc7d6879804fe667dc) by Grega Vrbančič).
- fix dependency issue for matplotlib on python 2.7.* ([6914538](https://github.com/NiaOrg/NiaPy/commit/6914538bf60b874129707d34988fcf7234d82263) by Grega Vrbančič).
- fix dependency issue with matplotlib ([7329cf9](https://github.com/NiaOrg/NiaPy/commit/7329cf9d2e9c6b014608ae9ad922caadbaa8f6a1) by Grega Vrbančič).
- fix dependencies versions. version bump to 2.0.0rc4 ([9e12d63](https://github.com/NiaOrg/NiaPy/commit/9e12d632a32b24c24652627d65a141f956050e2f) by Grega Vrbančič).
- fix travis.yml ([7f8f35e](https://github.com/NiaOrg/NiaPy/commit/7f8f35efcc0c376880bd443eae1f7106ae53ab0d) by Grega Vrbančič).
- fix travis config for python 3.7 ([0d92488](https://github.com/NiaOrg/NiaPy/commit/0d92488ced9b6eada3e6408ed54c955d200f7c82) by Grega Vrbančič).
- fix meta.yaml to build generic  anaconda package ([953432e](https://github.com/NiaOrg/NiaPy/commit/953432e078d7714be663f8b06d680ccecd776493) by Grega Vrbančič).
- fixes recipe. add envs for ci tests. etc ([b165b73](https://github.com/NiaOrg/NiaPy/commit/b165b73c906cf19abceef94ca458848f23d12e6b) by Grega Vrbančič).
- Fixes for return when stopping criteria when searching for maxima of problem ([1344f58](https://github.com/NiaOrg/NiaPy/commit/1344f58764785f0d19dac9c0e82117badc57482b) by Klemen).
- Fixed issue where worse conditions are accepted. ([c82f43e](https://github.com/NiaOrg/NiaPy/commit/c82f43ea53c49ea916c5d27373d5d02b4f3e32ca) by kivanc guckiran).
- Fix for random number ([8c430c9](https://github.com/NiaOrg/NiaPy/commit/8c430c97a1b91a2a06c544d6a1ad22dfde8ce0e2) by Klemen).
- Fixes for structure change ([a2f7a02](https://github.com/NiaOrg/NiaPy/commit/a2f7a026d6a7f83c2604ee20abb505ce40c0a0ca) by Klemen).
- Fixes for CMA-ES ([9a0052b](https://github.com/NiaOrg/NiaPy/commit/9a0052bf7751f4e39a2d7999372cdfc18263eb49) by Klemen).
- Fix for tabu search ([435fa44](https://github.com/NiaOrg/NiaPy/commit/435fa44f328514bcf31735f6aa0dc4f42eccffc0) by Klemen).
- Fix for simulated annealing algorithm ([8d29ca4](https://github.com/NiaOrg/NiaPy/commit/8d29ca495d977611b0fa60f2037c035676adf9ee) by Klemen).
- Fixed readme and added Tabu search algorithm ([fd030c7](https://github.com/NiaOrg/NiaPy/commit/fd030c7b153ef267222de3d76fd5cce303cae944) by Klemen).
- fix rtd conf ([63544aa](https://github.com/NiaOrg/NiaPy/commit/63544aa8e1bb6c097bcae0d26fa16d8861a8dfca) by GregaVrbancic).
- fix pipfile ([91e6100](https://github.com/NiaOrg/NiaPy/commit/91e6100dec6ada52b7ecd4d047b863cddba44678) by GregaVrbancic).
- fix codestyle ([69e1cea](https://github.com/NiaOrg/NiaPy/commit/69e1ceaeb22dd3fc781f547e199b51943688717d) by GregaVrbancic).
- fix documentation comments to render properly in algorithms package ([bb846c4](https://github.com/NiaOrg/NiaPy/commit/bb846c41d4b103cae5c09b26375c307de074af1d) by GregaVrbancic).
- fixed formating of benchmark comments to properrly render documentation. ([bfc20d1](https://github.com/NiaOrg/NiaPy/commit/bfc20d177cf1a340de935eddb286ea02527548e4) by GregaVrbancic).
- fix dependencies listing in docs ([0883374](https://github.com/NiaOrg/NiaPy/commit/08833745ef1b63d6ff0040496d8a858a2a745863) by GregaVrbancic).
- Fix for dynFWA and added new dynFWA-G algorithm ([4945793](https://github.com/NiaOrg/NiaPy/commit/494579346032d0c2e74105770e87a053d730d056) by Klemen).
- Fixes for Gravitational search algorithm ([6425225](https://github.com/NiaOrg/NiaPy/commit/64252257b130a810f83682a53fd17b9a7972d338) by Klemen).
- Fix for ES(1+ 1) and moved new implementation of jDE ([50c64d0](https://github.com/NiaOrg/NiaPy/commit/50c64d0dd43ac4b5fdb5fdf6a80204f17a9d6a25) by Klemen).
- Fix of NMM algorithm ([4be9921](https://github.com/NiaOrg/NiaPy/commit/4be9921b62685472263ee70019bbf802001c49ed) by Klemen).
- Fix KH ([ec9e0d4](https://github.com/NiaOrg/NiaPy/commit/ec9e0d42e02c298016654beea5e2e96588bfdfb1) by Klemen).
- Fixes for KH algorithm ([13138b9](https://github.com/NiaOrg/NiaPy/commit/13138b9944fa992fb16645087cfc08f667032b4e) by Klemen).
- Fixed problem type usage in code ([5950feb](https://github.com/NiaOrg/NiaPy/commit/5950feb4b10a5a6d4f5ed5912f5cca3cc28d7014) by Klemen).
- Fixes for ES algorithms ([a0a377b](https://github.com/NiaOrg/NiaPy/commit/a0a377b7f586dd82a25525387347b661497e6330) by Klemen).
- Fixed problem in SCA algorithm, added beter solution fixing method ([ce83ad3](https://github.com/NiaOrg/NiaPy/commit/ce83ad30de6d81647c9e672ab95a91d7f9ff6c81) by Klemen).
- Fixes for GA algorithm. ([4b1229b](https://github.com/NiaOrg/NiaPy/commit/4b1229b23c542aa4c734cdead502305d8f3a05d7) by Klemen).
- Fix updating current position for particles in MKE algorithm ([32edd7e](https://github.com/NiaOrg/NiaPy/commit/32edd7e38849d4fa8083a7839108e27418d0efeb) by Klemen).
- Fixed DE algorithm and full implementation of mutational strategys ([1fddef9](https://github.com/NiaOrg/NiaPy/commit/1fddef95a7fb60dd1187afd60f51a7e82d38a6be) by Klemen).
- Fixes for pylint tests ([8550edd](https://github.com/NiaOrg/NiaPy/commit/8550edd764190086dd4934e2d2650bb7df5fa712) by Klemen).
- Fixes for pycodestyle ([c08c5b0](https://github.com/NiaOrg/NiaPy/commit/c08c5b019f4413bf4c5155e1620b78b8ca9ac8ce) by Klemen).
- fix failing build ([a20a84f](https://github.com/NiaOrg/NiaPy/commit/a20a84f0cba5d64df1f57d6bb88d828cdd0e827e) by GregaVrbancic).
- Fixed DE evaluations counter ([2ee5a31](https://github.com/NiaOrg/NiaPy/commit/2ee5a31a73d4a78b7386bbb1d3d35cc17cdf0a53) by Uroš Mlakar).
- Fix renamed PyPI package ([9eab232](https://github.com/NiaOrg/NiaPy/commit/9eab232f64bd2f0337ba874e9bb382db0b51cb8a) by Jace Browning).

### Changed

- Changed package name to lowercase ([3bb1286](https://github.com/NiaOrg/NiaPy/commit/3bb12864f5e68b4a7d202ce58ca9e228216e7a90) by zStupan).
- changed source of random generation, tests added ([0a23957](https://github.com/NiaOrg/NiaPy/commit/0a239575225a5b35c8e68e491f84840b84efe952) by Luka Pečnik).
- Changed usage of print to logger printing ([8f86c41](https://github.com/NiaOrg/NiaPy/commit/8f86c41b99421f5cb4aefc1d8c8e2d2f3301c888) by Klemen).

### Removed

- Removed vim comment ([f64ad78](https://github.com/NiaOrg/NiaPy/commit/f64ad78582d2d5550610a10a98ba224a3c11f32e) by zStupan).
- Removed Infinity function (duplicate of Csendes) ([94cca09](https://github.com/NiaOrg/NiaPy/commit/94cca093aa2b3e93be815b070d86aa8c38c49d6d) by zStupan).
- remove export directory (#327) ([cc77c26](https://github.com/NiaOrg/NiaPy/commit/cc77c26661e25a1c798c506183f6bfe36f7ad7c6) by zStupan).
- Remove ThrowingTask and CountingTask (#323) ([d396b0e](https://github.com/NiaOrg/NiaPy/commit/d396b0e39da97d7e9b80a3021abdb075cf92ee26) by zStupan).
- Removed algohm and benchmark utility classes. ([fedfd5f](https://github.com/NiaOrg/NiaPy/commit/fedfd5f94a029593d7ae78430e8c3bb2d757631b) by zStupan).
- removed type_parameters method, fixed examples. ([5c94493](https://github.com/NiaOrg/NiaPy/commit/5c9449325069ec9abdc667e5dc1a2c752644852a) by zStupan).
- removed statistics utility ([aaddf8d](https://github.com/NiaOrg/NiaPy/commit/aaddf8d4746805233d4b7131306e1eb8f156cfa4) by zStupan).
- removed __future__ imports ([3e67c4f](https://github.com/NiaOrg/NiaPy/commit/3e67c4f80e4ac8e3dee7a66c0100a605d21a51c9) by zStupan).
- removed duplicated tests ([3d068e3](https://github.com/NiaOrg/NiaPy/commit/3d068e33bba6a5b0ba7276e18bbc39b634e7776e) by zStupan).
- Removed scipy dependency ([333928a](https://github.com/NiaOrg/NiaPy/commit/333928abfbe522ef2f9dcbd279763bac89ebd95c) by zStupan).
- Removed unnecessary index reset in runIteration ([e5454c4](https://github.com/NiaOrg/NiaPy/commit/e5454c41dc3b01e6e610b8d94b42bbe16d6351ce) by zStupan).
- Remove PyLint and cleanup ([4fe4945](https://github.com/NiaOrg/NiaPy/commit/4fe4945debd4aea37419fe5b5413804569844381) by Grega Vrbančič).
- Remove pylint dependency from Pipfile ([107844b](https://github.com/NiaOrg/NiaPy/commit/107844b44ae6a16bbf63ed964f675059c392e5f2) by Grega Vrbančič).
- remove python 3.8 target, due to incompatibility issues with scipy and numpy libraries. ([4e5adca](https://github.com/NiaOrg/NiaPy/commit/4e5adca1b17da223968348ee3ddfc3689fe9f97a) by Grega Vrbančič).
- remove class which is not algorithm from list. ([bf6d5cd](https://github.com/NiaOrg/NiaPy/commit/bf6d5cdd5a2c204382194440a53fe1d9cd4b0e22) by Grega Vrbančič).
- Removed old files ([8c7636e](https://github.com/NiaOrg/NiaPy/commit/8c7636ea598a70c49bd17f9e434b30852b93b311) by KlemenLapTop).
- Remove unused algorithms from main files ([f9f576d](https://github.com/NiaOrg/NiaPy/commit/f9f576ddcd70d8c00e108ce7144dbd7121edb04a) by KlemenLapTop).
- Removed some bolted code ([f9968a7](https://github.com/NiaOrg/NiaPy/commit/f9968a7177a4b51a6d71c4e8a1a9cae33e4eb196) by KlemenLapTop).
- remove 3.7 env because of unsupported some dev dependencies ([061de34](https://github.com/NiaOrg/NiaPy/commit/061de340f6ce0ede0a5c62a701f928aadba632c5) by Grega Vrbančič).
- Removed newer verison of Python ([8a83382](https://github.com/NiaOrg/NiaPy/commit/8a83382be9a17b75c66e5f4f20b3699cd20fd596) by Klemen).
- Removed build files for cec competions ([f3f82df](https://github.com/NiaOrg/NiaPy/commit/f3f82df4e4f8def79a5c2ceb48ec0869aa7efb62) by Klemen).

## [1.0.1](https://github.com/NiaOrg/NiaPy/releases/tag/1.0.1) - 2018-03-21

<small>[Compare with 1.0.0](https://github.com/NiaOrg/NiaPy/compare/1.0.0...1.0.1)</small>

### Added

- add dependencies list to README with link to development dependencies list. ([35046d3](https://github.com/NiaOrg/NiaPy/commit/35046d37cff92e213c08e6bc678a0eb2e5246792) by GregaVrbancic).

### Fixed

- fix ([20148a9](https://github.com/NiaOrg/NiaPy/commit/20148a97f43ddbf3958af59d0d35547e749cf51e) by lucijabrezocnik).
- fix paper title ([3fdd630](https://github.com/NiaOrg/NiaPy/commit/3fdd630d6d3a41936a4f0ff3a68f53d6619d5b2c) by GregaVrbancic).
- fix paper styling ([8e8df85](https://github.com/NiaOrg/NiaPy/commit/8e8df85c42955fe2ed467fc302ee6c864c73fc25) by GregaVrbancic).

## [1.0.0](https://github.com/NiaOrg/NiaPy/releases/tag/1.0.0) - 2018-02-28

<small>[Compare with first commit](https://github.com/NiaOrg/NiaPy/compare/cd5a1ff3e1c9f426fde8b40a625abc654c5434c2...1.0.0)</small>

### Added

- add scripts for running all examples ([8de916b](https://github.com/NiaOrg/NiaPy/commit/8de916bfaa2591945233b48d05886eca0938fb06) by GregaVrbancic).
- add getting started guide ([df35aed](https://github.com/NiaOrg/NiaPy/commit/df35aed68a9d811f813749acee810fb2b60cd87b) by Grega Vrbančič).
- added test for PSO ([5a38f5e](https://github.com/NiaOrg/NiaPy/commit/5a38f5e490783581193ddc62d087811c4fe800b1) by firefly-cpp).
- add testing section to documentation ([c7e87bb](https://github.com/NiaOrg/NiaPy/commit/c7e87bba5b7fd8bd0765a02e1f403f870b55b74f) by GregaVrbancic).
- add documentation for support ([7d3542d](https://github.com/NiaOrg/NiaPy/commit/7d3542d7596a154ecc027046ab29c98384599756) by GregaVrbancic).
- add NiaPy logo to index ([20d09c3](https://github.com/NiaOrg/NiaPy/commit/20d09c3b0e299966b6710a9119621c5f1e752e32) by GregaVrbancic).
- adding documentation ([ae0285a](https://github.com/NiaOrg/NiaPy/commit/ae0285aba97c692fdf571bd722d678e95d888a1a) by GregaVrbancic).
- add full sphinx documentation structure. ([4a3495a](https://github.com/NiaOrg/NiaPy/commit/4a3495a791657a739170e3c965b8e31ff4e0ba7f) by GregaVrbancic).
- add basic class documentation for algorithms ([3878ff1](https://github.com/NiaOrg/NiaPy/commit/3878ff1db474b534df3b122f9c7eea497a98ca02) by GregaVrbancic).
- add .readthedocs.yml ([3351859](https://github.com/NiaOrg/NiaPy/commit/3351859e34b387a1abaa9fccf40df2790a7a0cc6) by GregaVrbancic).
- add basic documentation structure ([91ea6c9](https://github.com/NiaOrg/NiaPy/commit/91ea6c9ee5e920281caeefbbb14916ab85d22b10) by GregaVrbancic).
- add basic documentation using Sphinx ([a553637](https://github.com/NiaOrg/NiaPy/commit/a553637fde03e0611f2d8715c28205ac241bd9f6) by GregaVrbancic).
- add MinGW guide ([a25c743](https://github.com/NiaOrg/NiaPy/commit/a25c74329b20878f971ea2f7a3f85461a144f1a0) by GregaVrbancic).
- add os compatibillity fixes. ([600abd6](https://github.com/NiaOrg/NiaPy/commit/600abd6923629d09afe5cd6abf059ba593206e9e) by GregaVrbancic).
- add some mingw installation guide text ([14f24ac](https://github.com/NiaOrg/NiaPy/commit/14f24ac606316593331d9efc5a6b15aa95c3ec14) by GregaVrbancic).
- add beginning of begginers guide. ([b9bb231](https://github.com/NiaOrg/NiaPy/commit/b9bb23186edcaab2244c911fbd3ff5bbaf541219) by Grega Vrbančič).
- Add ABC example to README.md ([44f58f0](https://github.com/NiaOrg/NiaPy/commit/44f58f047cfc252359f4813b74f7d53de0211602) by Grega Vrbančič).
- add basic latex export ([3ed416a](https://github.com/NiaOrg/NiaPy/commit/3ed416a695636a64b51dfa75638219415f835dc6) by GregaVrbancic).
- add comment of arguments for fpa.py ([cb973fb](https://github.com/NiaOrg/NiaPy/commit/cb973fb908dd42981b1715ada3014430d424a132) by rhododendrom).
- add tabulate dependency. ([d34352e](https://github.com/NiaOrg/NiaPy/commit/d34352eab56f4ad1a1bb69d2637673153d668dc7) by GregaVrbancic).
- add runner export to xlsx ([ad347e9](https://github.com/NiaOrg/NiaPy/commit/ad347e9443746845bbf12c0c53d63eea4228b50e) by GregaVrbancic).
- add runner fixes. add runner export to json ([43a8f00](https://github.com/NiaOrg/NiaPy/commit/43a8f0082c20439077cf4413a334156f017177b1) by GregaVrbancic).
- add abc to runner ([b1157c1](https://github.com/NiaOrg/NiaPy/commit/b1157c1943a1ed6077a04d8c8a32bce1bdfc9f55) by GregaVrbancic).
- add entries in README.md ([1ad4bd0](https://github.com/NiaOrg/NiaPy/commit/1ad4bd013d16659a157fa31c61931ec92012be3b) by GregaVrbancic).
- add schwefel variation implementations. ([2e9ff89](https://github.com/NiaOrg/NiaPy/commit/2e9ff89b1af22af2bf72eb492385878a7b2e357f) by GregaVrbancic).
- add whitley function implementation ([8d05b28](https://github.com/NiaOrg/NiaPy/commit/8d05b28a69029f7c377dbd5e42e6edbca30cdf3f) by GregaVrbancic).
- add contributors list to README.md ([7b2c59a](https://github.com/NiaOrg/NiaPy/commit/7b2c59a373c5b67539bfdc36cc58ae686c259b1f) by Grega Vrbančič).
- Added jDE,PSO,ABC,GA(buggy code) ([0f1e3a6](https://github.com/NiaOrg/NiaPy/commit/0f1e3a690153c12d696b3a35e7db4a15c067981d) by Uroš Mlakar).
- add support for all algorithms in Runner. add example usage with test. ([95ce127](https://github.com/NiaOrg/NiaPy/commit/95ce127f5ec54a7c9570f4cc146cf5be4a01b5af) by GregaVrbancic).
- add support for custom benchmark in runner. ([8f058c6](https://github.com/NiaOrg/NiaPy/commit/8f058c6020c07fa68bbfe170d2583913713f9d23) by GregaVrbancic).
- add support for DE algorithm ([791eb24](https://github.com/NiaOrg/NiaPy/commit/791eb24699c5d6198be2cb5b5f1ff32a5f739ea4) by Grega Vrbančič).
- add basic structure for runner ([20e4f29](https://github.com/NiaOrg/NiaPy/commit/20e4f291aed300984ed92cb73f93a30a4a422fb8) by GregaVrbancic).
- add modified algorithm implementation  (#17) ([b39ade5](https://github.com/NiaOrg/NiaPy/commit/b39ade59922e77897ae703afed09f1248dd3aba8) by Grega Vrbančič).
- add fpa example. update README.md with example. ([f9c33ec](https://github.com/NiaOrg/NiaPy/commit/f9c33ec320a4acac1f8991d123fd97a438b95995) by GregaVrbancic).
- add benchmarks module ([9d22ae6](https://github.com/NiaOrg/NiaPy/commit/9d22ae63c566893585aea6e3f0a64116ef1ffada) by GregaVrbancic). 	modified: NiaPy/__init__.py, 	new file: NiaPy/benchmarks/__init__.py, 	modified: NiaPy/benchmarks/rastrigin.py, 	modified: NiaPy/benchmarks/rosenbrock.py, 	modified: NiaPy/benchmarks/sphere.py
- add missing test file ([9a9c510](https://github.com/NiaOrg/NiaPy/commit/9a9c510295d459ee7e5dd0bfe4f757d4f4ace282) by GregaVrbancic).
- add simple test ([d241db1](https://github.com/NiaOrg/NiaPy/commit/d241db16e7848186387a86755b30da1b855ee6a8) by GregaVrbancic).
- add PR and issue templates. add some documentation ([f528731](https://github.com/NiaOrg/NiaPy/commit/f528731fa3a227485df1dddce0c4710d42ad8ca3) by Grega Vrbančič).
- added reference for DE ([dfab1a6](https://github.com/NiaOrg/NiaPy/commit/dfab1a634ab8b9ecc9ab3e26c802bdd34d6b2c50) by firefly-cpp).
- add needed dependencies (#7) ([8c5564c](https://github.com/NiaOrg/NiaPy/commit/8c5564c11c9affd9e8f025cb3b4f909a1c839331) by Grega Vrbančič).
- adding flower pollination algorithm ([0fec37f](https://github.com/NiaOrg/NiaPy/commit/0fec37f9483f0bf0a4fab625356ad3a41028c685) by rhododendrom).
- add hybrid bat algorithm implementation with example ([2c86e04](https://github.com/NiaOrg/NiaPy/commit/2c86e043717e01bac591d435b8cf6f02fd40ecb9) by GregaVrbancic).
- add content to README.md ([6c153a8](https://github.com/NiaOrg/NiaPy/commit/6c153a849b16a1063dd8385b35f036467757f888) by GregaVrbancic).
- add 2.7.14 python environment to .travis.yml ([abbcb45](https://github.com/NiaOrg/NiaPy/commit/abbcb45474024700e7a90d33ebc35d07e5be7f94) by GregaVrbancic).
- add featuring algorithms in README.md ([56b3891](https://github.com/NiaOrg/NiaPy/commit/56b3891821b33f241bc88b2d599afa7be92336fa) by GregaVrbancic).
- add disclaimer to README.md ([893a1b9](https://github.com/NiaOrg/NiaPy/commit/893a1b93348586cd9719d3152856205e2e8f9c0d) by GregaVrbancic).

### Fixed

- fix algorithms docs ([d885664](https://github.com/NiaOrg/NiaPy/commit/d885664e3ac1a31cf63263a7b16962a1d17c9aab) by GregaVrbancic).
- fix README.rst ([667b018](https://github.com/NiaOrg/NiaPy/commit/667b018199683058136f6f4e67e4932ac7413f46) by GregaVrbancic).
- fix cs code style ([a145abf](https://github.com/NiaOrg/NiaPy/commit/a145abfd82d9548aedaf0b71c1d594b16d2b0e79) by Grega Vrbančič).
- fixes PyPI project description style ([1fb9b90](https://github.com/NiaOrg/NiaPy/commit/1fb9b9033dccc0bb72e7672455c0c2da6545119b) by GregaVrbancic).
- fixes image issue in PyPI project description ([bf90995](https://github.com/NiaOrg/NiaPy/commit/bf90995232af990e920a2ba2009594a4fc5da787) by GregaVrbancic).
- fixes build scripts. version bump. ([8dda8e5](https://github.com/NiaOrg/NiaPy/commit/8dda8e5cc8c9a44bb0ec7ea51028d3f1a9008a7b) by GregaVrbancic).
- fixes PyPI project description. version bump. ([f0c7b5c](https://github.com/NiaOrg/NiaPy/commit/f0c7b5c1bac6743e5e03c676286980af931bd3af) by GregaVrbancic).
- fix ([8bdee89](https://github.com/NiaOrg/NiaPy/commit/8bdee890fcd529c64c33839c1836db94d0eb3803) by Lucija Brezočnik).
- fix code for python versions compatibillity ([94d605f](https://github.com/NiaOrg/NiaPy/commit/94d605fe14da9cd9b471ca5bb86d78aec5e8ed6c) by GregaVrbancic).
- fix call method ([219d691](https://github.com/NiaOrg/NiaPy/commit/219d691d337c1dadc7cd4daea0a8e1bbf45b2fb3) by GregaVrbancic).
- fix code style issues ([44eeb0b](https://github.com/NiaOrg/NiaPy/commit/44eeb0b3f6113e876da0e5d67f623a6dd0c8b6a0) by GregaVrbancic).
- fix build ([f8dab84](https://github.com/NiaOrg/NiaPy/commit/f8dab84a9a84c6bb5a9315ca07c3052edee53309) by Lucija Brezočnik).
- fix docs ([e9c4c60](https://github.com/NiaOrg/NiaPy/commit/e9c4c608bb4fc7bea49524da84004a5d16d7a929) by Grega Vrbančič).
- fixes on jDE ([ef5dfcf](https://github.com/NiaOrg/NiaPy/commit/ef5dfcf6607b61602cf6ca2a25b61c4a3fdd1342) by firefly-cpp).
- fixes ([f4b2673](https://github.com/NiaOrg/NiaPy/commit/f4b2673a60f2076ebb012fefc02c480fb98a3c4f) by Grega Vrbančič).
- fix code style ([06d7c71](https://github.com/NiaOrg/NiaPy/commit/06d7c7189b6e952dd4fe37cc8e3d785ced2013c0) by Grega Vrbančič).
- Fixed some problems in CS ([062855b](https://github.com/NiaOrg/NiaPy/commit/062855ba0473cfb9e08f1d587ad8f4edec04c2c9) by rhododendrom).
- fix auto build docs ([ecf9a4e](https://github.com/NiaOrg/NiaPy/commit/ecf9a4e347ddad8d7f306c84d6b400db4b22a397) by GregaVrbancic).
- fix docs build ([97359ea](https://github.com/NiaOrg/NiaPy/commit/97359ea27e18938f6358563d26acf0db55ad52ec) by GregaVrbancic).
- fix indent ([b56c412](https://github.com/NiaOrg/NiaPy/commit/b56c412700b9e741a02ff3fa62a68edde3eae9be) by lucijabrezocnik).
- fix codestyle ([b3bc7ab](https://github.com/NiaOrg/NiaPy/commit/b3bc7abee38f744daaccce48d007c3f610081de0) by Grega Vrbančič).
- fixing codestyle ([6f7de3b](https://github.com/NiaOrg/NiaPy/commit/6f7de3b203607fa2ae4bccea50fa80c066c925dc) by Grega Vrbančič).
- Fixed evals, added cuckoo search ([372ddbe](https://github.com/NiaOrg/NiaPy/commit/372ddbe8998b3fc18439688ae860308410ee92e2) by Uroš Mlakar).
- fix issues ([dbf2c1f](https://github.com/NiaOrg/NiaPy/commit/dbf2c1f9b76aa6193cdabe4dac93ba191218d5b1) by Lucija Brezočnik).
- fix setup.py ([a86d191](https://github.com/NiaOrg/NiaPy/commit/a86d191198cb9cf3dbc78218278ae0e1e64f3339) by GregaVrbancic).
- fix division by 0 ([0e9e112](https://github.com/NiaOrg/NiaPy/commit/0e9e1124a72e36f0b6aaf5114da137e9e619eba6) by GregaVrbancic).
- fix latex export ([6f8895d](https://github.com/NiaOrg/NiaPy/commit/6f8895ddc3a5ba8c53a51ba2c83080fe1f6f9af6) by GregaVrbancic).
- fix code style of function tests ([d37a920](https://github.com/NiaOrg/NiaPy/commit/d37a920283b8310dcfc32550941d76718cf25192) by GregaVrbancic).
- fixed ([d27d2c8](https://github.com/NiaOrg/NiaPy/commit/d27d2c8aafd9b42bcc76b00cbde850de2d318ab9) by lucijabrezocnik).
- fix code style syntax ([613bd03](https://github.com/NiaOrg/NiaPy/commit/613bd03ac1275f09cb4f9e1888929f5296a20a45) by Grega Vrbančič).
- fix merge ([1253298](https://github.com/NiaOrg/NiaPy/commit/1253298405498701c0468dac60e2cd06542a9a2a) by GregaVrbancic).
- fix code style and comment ([116ff3a](https://github.com/NiaOrg/NiaPy/commit/116ff3a7c8e0bba50e1bb12b01681208e79b0247) by GregaVrbancic).
- fix bounds for sphere function ([d669d11](https://github.com/NiaOrg/NiaPy/commit/d669d11ab9904b576251e5a9a2a47c0bc8e10b93) by GregaVrbancic).
- fix issues with benchmarks. ([58badd2](https://github.com/NiaOrg/NiaPy/commit/58badd2ad4c5565751339a9118aba04a1826ee0e) by GregaVrbancic).
- fix logger ([f6ac839](https://github.com/NiaOrg/NiaPy/commit/f6ac839ffdd6fc2ff31148d0dcbf28916f335c64) by GregaVrbancic).
- fix old class notation ([a1bc347](https://github.com/NiaOrg/NiaPy/commit/a1bc347752dae41222da5dff3c9958348bc39354) by GregaVrbancic).
- fix test code style ([4a4df88](https://github.com/NiaOrg/NiaPy/commit/4a4df88bbea889b066e02a6704d46e64945d7886) by GregaVrbancic).
- fixing indentation ([c80aa38](https://github.com/NiaOrg/NiaPy/commit/c80aa38fd3aa8bd4988867c3af8c0d84a170cae5) by firefly-cpp).

### Changed

- changes ([951a224](https://github.com/NiaOrg/NiaPy/commit/951a224aad100fbfb1c3b9f44a7c7b7348ab7df6) by firefly-cpp).
- changes in PSO ([e3f0066](https://github.com/NiaOrg/NiaPy/commit/e3f00661facb32f0c08fd17ea5e450dea62d80c9) by firefly-cpp).
- changes in DE & jDE ([b579a8a](https://github.com/NiaOrg/NiaPy/commit/b579a8ab418001d5360d086cf0e5d99dc9eef745) by rhododendrom).
- changes in CS ([30cd1af](https://github.com/NiaOrg/NiaPy/commit/30cd1aff1ee688c3f217abb232f8bc428dd158d1) by rhododendrom).
- changes in README ([df761d8](https://github.com/NiaOrg/NiaPy/commit/df761d8d57392357f58b3fa1ca84278de12a1a13) by firefly-cpp).
- changes in FA, HBA ([f6685cf](https://github.com/NiaOrg/NiaPy/commit/f6685cfd903c94d5ca7fe5314a45c66d74c6b84c) by firefly-cpp).
- changed FPA ([6c9f445](https://github.com/NiaOrg/NiaPy/commit/6c9f4458bb2b69270aca552a887c6b46e351a863) by firefly-cpp).
- changed gwo ([246d84e](https://github.com/NiaOrg/NiaPy/commit/246d84e01b268c6188cbcb36d38ce23918efd8f5) by firefly-cpp).

### Removed

- remove print ([ab9582f](https://github.com/NiaOrg/NiaPy/commit/ab9582fcab234d9e0e173ce1ea229880d1fdb618) by firefly-cpp).
- remove tabulate dependency ([9ed388b](https://github.com/NiaOrg/NiaPy/commit/9ed388b82ff17da0646997c5983fa2cbe3864fd0) by GregaVrbancic).

## [2.6.0](https://github.com/NiaOrg/NiaPy/releases/tag/2.6.0) - 2025-11-21

<small>[Compare with v2.5.2](https://github.com/NiaOrg/NiaPy/compare/v2.5.2...2.6.0)</small>

### Fixed

- fix: dependecies and conda build (#720) ([2f86304](https://github.com/NiaOrg/NiaPy/commit/2f86304188d1ce8b4f511f65949711a82ab2bf97) by Grega Vrbančič). Co-authored-by: Copilot <175728472+Copilot@users.noreply.github.com>, Co-authored-by: Copilot <198982749+Copilot@users.noreply.github.com>, Co-authored-by: GregaVrbancic <1894788+GregaVrbancic@users.noreply.github.com>

## [v2.5.2](https://github.com/NiaOrg/NiaPy/releases/tag/v2.5.2) - 2025-01-06

<small>[Compare with v2.5.1](https://github.com/NiaOrg/NiaPy/compare/v2.5.1...v2.5.2)</small>

### Fixed

- Fix ([54ef8df](https://github.com/NiaOrg/NiaPy/commit/54ef8df9166e8df9518ec4f0a3faca09a7d4ee86) by Grega Vrbančič).
- fix dependabot config ([109563f](https://github.com/NiaOrg/NiaPy/commit/109563f3b51ba16ff809ae9cffc2f7f2e8c1ded3) by Grega Vrbančič).
- Fix numpy 2.0 compatibility in ILSHADE implementation ([99cb246](https://github.com/NiaOrg/NiaPy/commit/99cb246ed483d5961d4ff17395732abcb85dced1) by Iztok Fister Jr.).

## [v2.5.1](https://github.com/NiaOrg/NiaPy/releases/tag/v2.5.1) - 2024-10-29

<small>[Compare with v2.3.1](https://github.com/NiaOrg/NiaPy/compare/v2.3.1...v2.5.1)</small>

### Added

- added run and test files ([362f5a9](https://github.com/NiaOrg/NiaPy/commit/362f5a933a149f76c1f9c421c44938f97c162e54) by Grega).

### Fixed

- fix: scout bee phrase of ABC ([81a4fd9](https://github.com/NiaOrg/NiaPy/commit/81a4fd92ea3834a0224835639aaf706eeb2340e0) by 陈薛强).
- fixed comma __init__.py ([2c6e4f2](https://github.com/NiaOrg/NiaPy/commit/2c6e4f29ef686102fedea8e4cc5e7039b2d0ced6) by GregaRubin).
- fixed numpy compatibility errors ([6ba82fa](https://github.com/NiaOrg/NiaPy/commit/6ba82fa28fb68644b2cee16976fd69d834709001) by zStupan).

## [v2.3.1](https://github.com/NiaOrg/NiaPy/releases/tag/v2.3.1) - 2024-05-17

<small>[Compare with v2.3.0](https://github.com/NiaOrg/NiaPy/compare/v2.3.0...v2.3.1)</small>

### Fixed

- fix: workflow for publishing to pypi ([9e61439](https://github.com/NiaOrg/NiaPy/commit/9e61439fb080b72deec22e8e96c7bd20772b981a) by Grega Vrbančič).

## [v2.3.0](https://github.com/NiaOrg/NiaPy/releases/tag/v2.3.0) - 2024-05-17

<small>[Compare with v2.2.0](https://github.com/NiaOrg/NiaPy/compare/v2.2.0...v2.3.0)</small>

## [v2.2.0](https://github.com/NiaOrg/NiaPy/releases/tag/v2.2.0) - 2024-05-17

<small>[Compare with 2.1.0](https://github.com/NiaOrg/NiaPy/compare/2.1.0...v2.2.0)</small>

### Added

- add example code ([de3a522](https://github.com/NiaOrg/NiaPy/commit/de3a5229dfd366634ab0321e6421ba9817519450) by zStupan).

### Removed

- Remove TestingTask class ([d783f69](https://github.com/NiaOrg/NiaPy/commit/d783f69f6049c9baa6dc79189c47e1ac16d96a75) by zStupan).

## [2.1.0](https://github.com/NiaOrg/NiaPy/releases/tag/2.1.0) - 2023-12-19

<small>[Compare with 2.0.5](https://github.com/NiaOrg/NiaPy/compare/2.0.5...2.1.0)</small>

### Added

- Add repology badge ([6d56ff5](https://github.com/NiaOrg/NiaPy/commit/6d56ff579d42c5a4960f7ff5e7d482628bdb3967) by Iztok Fister Jr).
- Added pyproject.toml and poetry lock ([f459f56](https://github.com/NiaOrg/NiaPy/commit/f459f56152fa8da1e027d125233f44931706bff0) by zStupan).
- added before_run and after_run callbacks. added a reference to the algorithm in Callback class ([f54f7c2](https://github.com/NiaOrg/NiaPy/commit/f54f7c2008a20eee90ce1447406bfd7e3fa9dcab) by zStupan).
- added callback example ([ea82514](https://github.com/NiaOrg/NiaPy/commit/ea82514dff8aa252652c7f7dd7ad059d91721c92) by zStupan).
- Added callbacks, removed the run_task and iteration_generator methods, moved functionallity to Algorithm.run ([cc08dac](https://github.com/NiaOrg/NiaPy/commit/cc08dac1163f96bb6ee2ed394a333ebe730b2582) by zStupan).

### Fixed

- fixed tests ([a9e68b4](https://github.com/NiaOrg/NiaPy/commit/a9e68b4f9f3926aaa5ee586c0fc69a0fc597bf90) by zStupan).
- fix pypi workflow ([5966cf3](https://github.com/NiaOrg/NiaPy/commit/5966cf330a89ec282008d0395cab47e4261b7e89) by zStupan).
- fix docs warnings ([ab71ddc](https://github.com/NiaOrg/NiaPy/commit/ab71ddcd5b840fdc4032eeec44d37f9be8be91c0) by zStupan).

### Removed

- removed unused files ([a48d1ff](https://github.com/NiaOrg/NiaPy/commit/a48d1ffd342aea27dbb1f81780acca7ed8fddce5) by zStupan).
- remove pytest-custom-exit-code plugin ([90a15ed](https://github.com/NiaOrg/NiaPy/commit/90a15ed1b9cb85c399616370d9f76f182ef59f43) by zStupan).

## [2.0.5](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.5) - 2023-03-26

<small>[Compare with 2.0.4](https://github.com/NiaOrg/NiaPy/compare/2.0.4...2.0.5)</small>

### Fixed

- fixed exporting to excel ([45d0e5f](https://github.com/NiaOrg/NiaPy/commit/45d0e5ff3f0d327b21d35704af49b76370bc5da2) by zStupan).

## [2.0.4](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.4) - 2022-11-20

<small>[Compare with 2.0.3](https://github.com/NiaOrg/NiaPy/compare/2.0.3...2.0.4)</small>

### Fixed

- Fix lint errors ([51d46b2](https://github.com/NiaOrg/NiaPy/commit/51d46b22dbda926b8d69e8dbfedd8f3099db1d44) by zStupan).

## [2.0.3](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.3) - 2022-09-03

<small>[Compare with 2.0.2](https://github.com/NiaOrg/NiaPy/compare/2.0.2...2.0.3)</small>

### Fixed

- Fix issue with verions ([8c2db3e](https://github.com/NiaOrg/NiaPy/commit/8c2db3edac1b853facc90f1eaffc41e21b45a64d) by Grega Vrbančič).
- fixes in lshade.py ([25704ba](https://github.com/NiaOrg/NiaPy/commit/25704bae949238ef41ad93513c830554b45381bd) by Ales).
- fixes in  shade.py ([e6e5a4a](https://github.com/NiaOrg/NiaPy/commit/e6e5a4a37af903e081e7598718e4923b94886b0b) by Ales).

## [2.0.2](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.2) - 2022-05-22

<small>[Compare with 2.0.1](https://github.com/NiaOrg/NiaPy/compare/2.0.1...2.0.2)</small>

### Added

- Added get_parameters to ParticleSwarmOptimization ([9a392f6](https://github.com/NiaOrg/NiaPy/commit/9a392f60431ffa8069bc981257e1178627fbf315) by zStupan).

### Fixed

- Fix get_parameters ([c8acca8](https://github.com/NiaOrg/NiaPy/commit/c8acca835654449c08240416bb04cc075f883a28) by zStupan).

## [2.0.1](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.1) - 2022-03-05

<small>[Compare with 2.0.0](https://github.com/NiaOrg/NiaPy/compare/2.0.0...2.0.1)</small>

### Added

- Add instructions for install from AUR ([e437349](https://github.com/NiaOrg/NiaPy/commit/e43734905f8c60356b5e824f9f2ae0eec15a73c6) by Carlos Aznarán Laos).
- Add nice badge for showing the total downloads of this package (#370) ([08f24ff](https://github.com/NiaOrg/NiaPy/commit/08f24ffc79fe324bc9c66ee7186ef98633026005) by firefly-cpp). Co-authored-by: Grega Vrbančič <grega.vrbancic@gmail.com>
- Add incremental testing to main workflow supported with cache (#369) ([652f482](https://github.com/NiaOrg/NiaPy/commit/652f482c1212d60ffa156eeadd712a5a7b20b9c9) by Grega Vrbančič).
- Add pytest-testmon to reduce the execution time of tests. (#366) ([906db6c](https://github.com/NiaOrg/NiaPy/commit/906db6cbd082ebb3b4ac8f96e969914fba1860da) by Grega Vrbančič).

### Fixed

- fix formatting ([5b2c174](https://github.com/NiaOrg/NiaPy/commit/5b2c174c5d8c085191be1cea4dbbac1547cc4f90) by zStupan).
- Fix example ([9f0d807](https://github.com/NiaOrg/NiaPy/commit/9f0d8070946d3799cb94343b7d7821536ba27aea) by zStupan).
- fix broken flake8 ([6433e0e](https://github.com/NiaOrg/NiaPy/commit/6433e0e00857c530cdccc1d3e6c99e5b4b47a360) by zStupan).
- Fix setup error ([6f26a93](https://github.com/NiaOrg/NiaPy/commit/6f26a93703162726a949db5e2997e7c5a2ad0b59) by zStupan).
- Fix bash configuration in main workflow ([4f9108c](https://github.com/NiaOrg/NiaPy/commit/4f9108cebca729a8dd6d60c9569be29ea0846b14) by Grega Vrbančič).
- fixed linter error ([fe545db](https://github.com/NiaOrg/NiaPy/commit/fe545db33a31465bdefd0f3103cca2ef5c43f645) by zStupan).
- fixed Alpine2 test ([1bc80de](https://github.com/NiaOrg/NiaPy/commit/1bc80de124d7503d81f67c46ab55f54947a818c8) by zStupan).
- Fixed clonalg implementation ([d14257c](https://github.com/NiaOrg/NiaPy/commit/d14257ccb7868c7519ae72f8886d2e1722cc95e8) by zStupan).
- Fixed michalewicz references ([4e1324e](https://github.com/NiaOrg/NiaPy/commit/4e1324ed9988aa27999f5d8a86a29cb581a01981) by Francisco J. Solis).
- Fixed more typos in Python files ([5b38deb](https://github.com/NiaOrg/NiaPy/commit/5b38debe1f81788082153af59d2ce3a7c314eae4) by Francisco J. Solis).
- Fixed typos over comments on Python files ([3698516](https://github.com/NiaOrg/NiaPy/commit/3698516f1c46fc0e64e535ef5e87fce2f17e1351) by Francisco J. Solis).

## [2.0.0](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0) - 2021-12-27

<small>[Compare with 1.0.1](https://github.com/NiaOrg/NiaPy/compare/1.0.1...2.0.0)</small>

### Added

- Add badge for Fedora (#356) ([c707ed3](https://github.com/NiaOrg/NiaPy/commit/c707ed30a1f4011fd3e4d68f4e904022a8530d03) by firefly-cpp).
- Add test_loa.py ([393b495](https://github.com/NiaOrg/NiaPy/commit/393b49596aaca6ee56f179f31d82557feff45064) by AljoM).
- Added an algorithm ([8a323c0](https://github.com/NiaOrg/NiaPy/commit/8a323c0255ff302d599a8ff80833bfd15c80a985) by AljoM).
- Added run_loa.py ([8788848](https://github.com/NiaOrg/NiaPy/commit/8788848cea21e5bf0b84007fc993f812405d9a56) by AljoM).
- Added loa.py ([2d7f1d4](https://github.com/NiaOrg/NiaPy/commit/2d7f1d4d8dd15c778b3a7a2c02be3851a6c7d892) by AljoM).
- Added missing test problems. ([e7323ce](https://github.com/NiaOrg/NiaPy/commit/e7323ce952d3a67059014f4e78796016c43ed0c9) by zStupan).
- Added CLONALG. ([95df86c](https://github.com/NiaOrg/NiaPy/commit/95df86c51d37dbb9401cfa420bdf6800d42b34e8) by zStupan).
- Add Python 3.10 tag (#336) ([ae8e112](https://github.com/NiaOrg/NiaPy/commit/ae8e1128bfe07034d6cf6f2c930a9f6e7d2443bc) by firefly-cpp).
- added Problems.md ([bf7a5df](https://github.com/NiaOrg/NiaPy/commit/bf7a5df3f5727c4eaaa95c68bf7161953ef7a229) by zStupan).
- added feature selection tutorial ([57965bf](https://github.com/NiaOrg/NiaPy/commit/57965bfcf6143fa28b09ff73e7613a1ab079995a) by zStupan).
- added missing algorithms to factory ([9306a5c](https://github.com/NiaOrg/NiaPy/commit/9306a5c456ee9006780cdae3be95b32a342b8ed8) by zStupan).
- Added flag to enable/disable swarming ([a6bdd5e](https://github.com/NiaOrg/NiaPy/commit/a6bdd5e4f3d2a7deec6042aff92dd2685f05f264) by zStupan).
- Added factory util functions. ([0a401cc](https://github.com/NiaOrg/NiaPy/commit/0a401ccb25bda64b09a398a969da66f15aaea6d5) by zStupan).
- added a more robust backwards compatible check for main thread ([4bcd79f](https://github.com/NiaOrg/NiaPy/commit/4bcd79f14edfe1eb4adc9bd3f7ed5b89554e62bf) by zStupan).
- Added BFOA example ([fed0b20](https://github.com/NiaOrg/NiaPy/commit/fed0b204a2244af86732ec18e56257ce40aea095) by zStupan).
- Added BFOA implementation ([0b5b6a8](https://github.com/NiaOrg/NiaPy/commit/0b5b6a8c18b711284d47668f5c5311213811eb02) by zStupan).
- Added mean skipping NaNs and infs ([ca02a4d](https://github.com/NiaOrg/NiaPy/commit/ca02a4dd70ae99d027695ba1069c133a95297c0b) by Francisco J. Solis-Munoz).
- Add workflow for publish to anaconda, setup.py fixes (#259) ([16532a5](https://github.com/NiaOrg/NiaPy/commit/16532a5ef66356b043ac8731e5d666e8aaf43f76) by Grega Vrbančič).
- Add python 3.8 (#250) ([1526826](https://github.com/NiaOrg/NiaPy/commit/15268263e2709a71df970c9529a3eeb2d6a78498) by Grega Vrbančič).
- Added fixes for BA algorithms. ([26e8367](https://github.com/NiaOrg/NiaPy/commit/26e83675a2ec4ee36472fe5221886787348bfe96) by Klemen@Haxor).
- Added fixes for flake ([336aafe](https://github.com/NiaOrg/NiaPy/commit/336aafe6aedc562a8a513b60d7c0e99123ef3b0e) by Klemen@Haxor).
- Added some fixes to the examples ([3998385](https://github.com/NiaOrg/NiaPy/commit/399838510dca1f4a13d5d16e224a9cb7c01afb95) by Klemen@Haxor).
- Added some fixes for BA algorithms ([556c136](https://github.com/NiaOrg/NiaPy/commit/556c136d896b04095552147d890bc307d0bb4964) by Klemen@Haxor).
- Added fixed exampels ([7e9cafd](https://github.com/NiaOrg/NiaPy/commit/7e9cafdf32ce59bdb9045f6ca8c751be695eff5c) by Klemen Berkovic).
- Added some fixes for non ASCII ([9374895](https://github.com/NiaOrg/NiaPy/commit/9374895ba562a157550382c8da7a7d5171ec2dad) by Klemen@Haxor).
- Added new algorithms and test for them ([505d250](https://github.com/NiaOrg/NiaPy/commit/505d250376e16397a5278ea271db0d88bccefd2c) by Klemen@Haxor).
- Added some igneing for flake ([1eafb9f](https://github.com/NiaOrg/NiaPy/commit/1eafb9fc1a37d1edff00282bf5290b3cd0fffb05) by Klemen@Haxor).
- Added fixes for ploting method of convegence graph ([20460fe](https://github.com/NiaOrg/NiaPy/commit/20460fecb8d585dad388a1c63a1cf58c7c269b5d) by Klemen@Haxor).
- Added new tests for tasks and added fix for conv plot ([e92dd26](https://github.com/NiaOrg/NiaPy/commit/e92dd266466ab98666bed62cb1f1b41b40d0df85) by Klemen@Haxor).
- Added new fixes for tests. ([d6c518f](https://github.com/NiaOrg/NiaPy/commit/d6c518f49271bad73958c78d00677500de08267a) by Klemen@Haxor).
- Added fixes for tests ([3c8bb50](https://github.com/NiaOrg/NiaPy/commit/3c8bb50f76320bdde9659d328149e06fb665ab41) by Klemen@Haxor).
- Added some fixes for flake ([ef0a038](https://github.com/NiaOrg/NiaPy/commit/ef0a038b1851bbee7f86e459151079a4e616e0a8) by Klemen@Haxor).
- Added fixed runing problems based on docstrings ([cd6a10b](https://github.com/NiaOrg/NiaPy/commit/cd6a10b16bbe5eb3fd2b83728c1cfc08ca170472) by Klemen@Haxor).
- Added new fixes for tests ([2d52403](https://github.com/NiaOrg/NiaPy/commit/2d52403b81b3f108c591d2557a6a10d386c36b0a) by Klemen@Haxor).
- Added updated examples ([a9e46f9](https://github.com/NiaOrg/NiaPy/commit/a9e46f99dd4ce787da01deccba534701e8450458) by Klemen@Haxor).
- Added missing examples for the algorithms ([26af264](https://github.com/NiaOrg/NiaPy/commit/26af2643303455646f773c6c239dc5566f22394c) by Klemen@Haxor).
- Added fixes for SCA algorithm for new interface ([90f6f09](https://github.com/NiaOrg/NiaPy/commit/90f6f09959c25fc0ea3ad5ac1428f2b2d813d233) by Klemen@Haxor).
- Added fixes for MKE algorithm for new interface ([0e6423b](https://github.com/NiaOrg/NiaPy/commit/0e6423b5b3ecb737679ce268774332ad5f15c361) by Klemen@Haxor).
- Added fixes for MFO algorihm for new interface ([22f9a0a](https://github.com/NiaOrg/NiaPy/commit/22f9a0a5a975c1ccd4d1bc6c2ed2a0d4eee0a6ae) by Klemen@Haxor).
- Added fixes for MBO algoirhm for new interface ([56c18b2](https://github.com/NiaOrg/NiaPy/commit/56c18b2f4c99fd3e4368f898ff89390ba5aa6451) by Klemen@Haxor).
- Added fixes for KH algorithm for the new interface ([6003347](https://github.com/NiaOrg/NiaPy/commit/600334789838c741196e9b796a1dcf8ef632fd47) by Klemen@Haxor).
- Added fixes for HS algorithm for new interface ([9a17f44](https://github.com/NiaOrg/NiaPy/commit/9a17f447e0d39e6939a6cde42fbd075ab4f08c8c) by Klemen@Haxor).
- Added fixes for GWO algorithm for new interface ([d3e20e8](https://github.com/NiaOrg/NiaPy/commit/d3e20e8d738e3c40931e146bd6554c1f661ee950) by Klemen@Haxor).
- Added fixes for GSO algorithm for new interface ([4c22207](https://github.com/NiaOrg/NiaPy/commit/4c22207b1cdec0758db14ed6eb8939a89ee5dfb4) by Klemen@Haxor).
- Added fixes for GSA algorithm for new interface ([e14408b](https://github.com/NiaOrg/NiaPy/commit/e14408bdd5080f4fbd09a115038f0247ddd681ee) by Klemen@Haxor).
- Added fixes for GA algorithm for new interface ([6fc51bc](https://github.com/NiaOrg/NiaPy/commit/6fc51bcd84bf4db3b6102bf5578e88b71620260f) by Klemen@Haxor).
- Added fixes for FWA algorihtm for new interface ([de680bb](https://github.com/NiaOrg/NiaPy/commit/de680bb7a29f569703d3d938cda5856213546c21) by Klemen@Haxor).
- Added fixes for FSS algorithm for the new interface ([8310e9e](https://github.com/NiaOrg/NiaPy/commit/8310e9ed926c78f1f4e83f6011de49fcc767ad3f) by Klemen@Haxor).
- Added fixes for FPA algorithm for the new interface ([0cb319b](https://github.com/NiaOrg/NiaPy/commit/0cb319bd7f6bb296c9599d9372c6a84edf6bf6aa) by Klemen@Haxor).
- Added fixes for FOA algorithm for the new interface ([7fb43b1](https://github.com/NiaOrg/NiaPy/commit/7fb43b1abaf942d90783bd652e3d7c44babd4c8c) by Klemen@Haxor).
- Added fixes for FA algorithm for the new interface ([b8c79aa](https://github.com/NiaOrg/NiaPy/commit/b8c79aa671931b3d9235f31de28670b9eaa0a553) by Klemen@Haxor).
- Added fixes for ES algorithms for the new interface ([fbb51ac](https://github.com/NiaOrg/NiaPy/commit/fbb51acd2b3deaa8e0c40499b5d6c5e8a44ddba1) by Klemen@Haxor).
- Added fixes for DE algorithms for the new interface ([2800e0c](https://github.com/NiaOrg/NiaPy/commit/2800e0c4ddc220ef04671025538cd50ce1f0fd3b) by Klemen@Haxor).
- Added fixes for CSO algorihm for the new interface ([483283c](https://github.com/NiaOrg/NiaPy/commit/483283c427257cebe25911e0173277efa5895b19) by Klemen@Haxor).
- Added fixes for CS algorithm for the new interface ([b642ed2](https://github.com/NiaOrg/NiaPy/commit/b642ed25e7aaa5984a24030ec308774728c5382b) by Klemen@Haxor).
- Added fixes for CRO algorihtm for the new interface ([114f9a7](https://github.com/NiaOrg/NiaPy/commit/114f9a7f943102c661d64a851898ac055018aff6) by Klemen@Haxor).
- Added fixes for CA algorithm for the new interface ([1444601](https://github.com/NiaOrg/NiaPy/commit/1444601bc30e7616646175740975129fa570ea5d) by Klemen@Haxor).
- Added fixes for BEA algorithm for new interface ([3adc417](https://github.com/NiaOrg/NiaPy/commit/3adc417f313475f7eba697ea2309d36816472d22) by Klemen@Haxor).
- Added fixes for BA algorithm for new interface ([97e5a14](https://github.com/NiaOrg/NiaPy/commit/97e5a14b807f25329a52e9f37169bf313c03de3c) by Klemen@Haxor).
- Added fixes for PSO algorihm and added new PSO algorithms to the framework ([e83f545](https://github.com/NiaOrg/NiaPy/commit/e83f5451e58f59ab6b5c91ca135e951c7a20d86b) by Klemen@Haxor).
- Added pylint to the makefile ([416d91a](https://github.com/NiaOrg/NiaPy/commit/416d91a25197dee0f2e588798523a3b1b32db5fd) by Klemen@Haxor).
- Added documentation to the benchmarks ([fcafc4f](https://github.com/NiaOrg/NiaPy/commit/fcafc4f58f6398bee4c234434c7ceb3d84066d16) by Klemen@Haxor).
- Added documentation to benchmarks ([e5f534c](https://github.com/NiaOrg/NiaPy/commit/e5f534c079504227edd90fd011dc9512f6f2a18b) by Klemen@Haxor).
- Added some fixes for test functions ([0988707](https://github.com/NiaOrg/NiaPy/commit/0988707cc01dc45d2980c0bb80643f8c48fc84ee) by Klemen@Haxor).
- Added documentation to the ackley funciton ([f9b2830](https://github.com/NiaOrg/NiaPy/commit/f9b283079a57678bd09321fcd184c92c674f9de9) by Klemen@Haxor).
- Added some fixes for alpine function ([03cea49](https://github.com/NiaOrg/NiaPy/commit/03cea4938a7817ebbb6536e1c8fa494323314f32) by Klemen@Haxor).
- Added fixes for ackley function ([6fae029](https://github.com/NiaOrg/NiaPy/commit/6fae029946987c49a63bfadaa75653f435f03e57) by Klemen@Haxor).
- Added fixes for benchmark ([0f2ede3](https://github.com/NiaOrg/NiaPy/commit/0f2ede3559c76547c5c88575433c0a7337cc50df) by Klemen@Haxor).
- Added fixes for utility for the task ([b64a370](https://github.com/NiaOrg/NiaPy/commit/b64a370a30b71603e3e7931566dc681691499899) by Klemen@Haxor).
- Added some fixes for arg parser ([a20be4a](https://github.com/NiaOrg/NiaPy/commit/a20be4a897a499d1204b334a0db3e6837b7d404d) by Klemen@Haxor).
- Added some fixes for runner test ([f2b9f8d](https://github.com/NiaOrg/NiaPy/commit/f2b9f8d90a3f1428cac5525265b559638f28420f) by Klemen@Haxor).
- Added import fix ([d1561c2](https://github.com/NiaOrg/NiaPy/commit/d1561c2f68b75109b8b06bbab245eb4c46a846a6) by Klemen@Haxor).
- Added firxes for utiliy test ([387bffb](https://github.com/NiaOrg/NiaPy/commit/387bffb208085fdd925dc6647a16d5a7f9bd9907) by Klemen@Haxor).
- Added fixes for buld ([e48f50a](https://github.com/NiaOrg/NiaPy/commit/e48f50a7bebef682fc1fc27797bf9ede06613b89) by Klemen@Haxor).
- Added some fixes for return ([a72cb7d](https://github.com/NiaOrg/NiaPy/commit/a72cb7d98f28eb9cbde2d100a6e867a7a23667e8) by Klemen@Haxor).
- Added fix for cyclic import ([5829e33](https://github.com/NiaOrg/NiaPy/commit/5829e33f79b93fa2093655b44e633923d774bf57) by Klemen@Haxor).
- Added fixes for SA algorithm for new interface ([97664c7](https://github.com/NiaOrg/NiaPy/commit/97664c7e76cd83a9d758431b6e185634578f5cb2) by Klemen@Haxor).
- Added fixes for NMM algorithm for new interface ([26910e7](https://github.com/NiaOrg/NiaPy/commit/26910e70188ce6317198c90f863000dc89d0fd41) by Klemen@Haxor).
- Added fixes for HC algorithm for new interface ([2641219](https://github.com/NiaOrg/NiaPy/commit/264121937c79bf7316a36fdab9d87ba1d19f8edf) by Klemen@Haxor).
- Added fixes for ASO algorithm for new interface ([1715bcd](https://github.com/NiaOrg/NiaPy/commit/1715bcd12393473c7da4358283eb495792e643b5) by Klemen@Haxor).
- Added new development algorithm ([fcad87d](https://github.com/NiaOrg/NiaPy/commit/fcad87daea504fe0d3418ac1ede9d3db284ca384) by Klemen@Haxor).
- Added development versions of two algorithms ([7e04413](https://github.com/NiaOrg/NiaPy/commit/7e044138aa204fd57734c5a4828c20543991eeb4) by Klemen@Haxor).
- Added fixes for jDE algorithm for new interface ([61e0bd5](https://github.com/NiaOrg/NiaPy/commit/61e0bd5c365ffe33846a815e23680d0f10ea1de7) by Klemen@Haxor).
- Added fixes for HDE algorithms for new interface ([0b75d5d](https://github.com/NiaOrg/NiaPy/commit/0b75d5d60fbad6d67bb2a1514371b814e19c3c3c) by Klemen@Haxor).
- Added fixes for HBA algorithm for new interface ([6fe0f24](https://github.com/NiaOrg/NiaPy/commit/6fe0f24c226785dbb1a454824d4eeb0a4be03aec) by Klemen@Haxor).
- Added development versions of algorithms to package ([9748819](https://github.com/NiaOrg/NiaPy/commit/9748819847725c9348b74ffc8b446e5185298166) by Klemen@Haxor).
- Added fixes for ABC algorithm for new interface ([9a6bdfd](https://github.com/NiaOrg/NiaPy/commit/9a6bdfdda83f79414379c3dc593a3217176eaa15) by Klemen@Haxor).
- Added some samll updates for error reporting and some other fixes ([194774e](https://github.com/NiaOrg/NiaPy/commit/194774e8b6560711cf1a44559add1681d154c054) by Klemen@Haxor).
- Added updated test case for algorithms ([74859ec](https://github.com/NiaOrg/NiaPy/commit/74859ec48f8f32d9441df463565ebcadf7c4bc52) by Klemen@Haxor).
- Added updated algorithm interface ([769da15](https://github.com/NiaOrg/NiaPy/commit/769da153f74d7ce164cd01b9a845d070d4e3988f) by Klemen@Haxor).
- add 3.8 python version to CI ([31014c2](https://github.com/NiaOrg/NiaPy/commit/31014c20d041f2c5ee665b8a31f656c30d57ec7f) by Grega Vrbančič).
- Added Cat Swarm Optimization algorithm (#216) ([a49e283](https://github.com/NiaOrg/NiaPy/commit/a49e283fb3346546f5e37a1eb64235e49b92d06a) by mihaelmika).
- added CS example in README ([428a1f2](https://github.com/NiaOrg/NiaPy/commit/428a1f239078df348eca50740369d1450faa2ff1) by firefly-cpp).
- Added fixes for fpa ([179f6e8](https://github.com/NiaOrg/NiaPy/commit/179f6e81f20c908637d791a0355c7185cbbe2713) by Klemen Berkovic).
- Added fix for python 2.7.15 ([10a48fb](https://github.com/NiaOrg/NiaPy/commit/10a48fb5908f55135c7851f8045a515768243cfc) by KlemenLapTop).
- Added new version of files with fixes. ([b520f7f](https://github.com/NiaOrg/NiaPy/commit/b520f7f9592dc28daec393d5daed2d30c3d5b88d) by KlemenLapTop).
- Added fixes for python2 ([590a330](https://github.com/NiaOrg/NiaPy/commit/590a33016da4cd0d92f64170f5167dd28cab5467) by KlemenLapTop).
- Added new version of file ([1e671df](https://github.com/NiaOrg/NiaPy/commit/1e671df861960d9c4e59c01209affa85046139d4) by Klemen Berkovic).
- Added fixes for pylint ([db47fd9](https://github.com/NiaOrg/NiaPy/commit/db47fd9653797615f6a63ef698234bff53ad47a8) by Klemen Berkovic).
- Added new version of flies ([4f93edf](https://github.com/NiaOrg/NiaPy/commit/4f93edf3ace976902f4fb348135811c21e12e497) by Klemen Berkovic).
- Added fixes ([e9aa5ef](https://github.com/NiaOrg/NiaPy/commit/e9aa5ef2d2ce16bcb663c69e2e10f47612964e4e) by KlemenLapTop).
- Added fixes for documentation, algorithms and tests ([7c82353](https://github.com/NiaOrg/NiaPy/commit/7c823530c9649da9266c5fff19c2c75292c3776f) by Klemen Berkovic).
- Added new version of files ([40644e8](https://github.com/NiaOrg/NiaPy/commit/40644e88c789057fbd651ef85ee5ff58249deae7) by KlemenLapTop).
- Added new versions of files. ([71efc4f](https://github.com/NiaOrg/NiaPy/commit/71efc4f78efce7a1837c30344edd3fc06410f345) by Klemen Berkovic).
- Added new version of files. ([041b18f](https://github.com/NiaOrg/NiaPy/commit/041b18f021ef244223790d30927012c4603ce1a2) by Klemen Berkovic).
- Added new version of file. ([2822e07](https://github.com/NiaOrg/NiaPy/commit/2822e07f76ac98e67d656aa944db8088abd64007) by Klemen Berkovic).
- Added fixes for ABC algorithm. ([fa792b6](https://github.com/NiaOrg/NiaPy/commit/fa792b62618955767daa23d8fb5db3bebda08ecb) by Klemen Berkovic).
- Added documentation fixes and new fixes for new population initialization. ([bfee01b](https://github.com/NiaOrg/NiaPy/commit/bfee01beef0e5330153115e6d870a57fdb4377c3) by KlemenLapTop).
- Added new documentation and fixes for new interaface used. ([043616b](https://github.com/NiaOrg/NiaPy/commit/043616b8f235b032336bbb1a0cff1d940c5ed810) by KlemenLapTop).
- Added new doumentation strigs and some fixes ([92aa1b4](https://github.com/NiaOrg/NiaPy/commit/92aa1b4a2f1cf52280f874c72f3ab7414936d3de) by KlemenLapTop).
- Added new fixes and documentation ([75f5f51](https://github.com/NiaOrg/NiaPy/commit/75f5f516b2a78d52a1a9f89ae55772bf5a6bf1be) by Klemen Berkovic).
- Added new documentation strings ([094f7e3](https://github.com/NiaOrg/NiaPy/commit/094f7e377ca8f03dfacc584ffcacdbc453df2762) by KlemenLapTop).
- Added documentations ([b4fdf79](https://github.com/NiaOrg/NiaPy/commit/b4fdf79eb7f8416799992764cbfdb7d5a69f589d) by Klemen Berkovic).
- Added new documentation fixes ([bc07a15](https://github.com/NiaOrg/NiaPy/commit/bc07a15d847f1f047dc5c00d3d3576cfd11b8582) by KlemenLapTop).
- Added new docoumentation and some fixes to algorithms ([0b649bc](https://github.com/NiaOrg/NiaPy/commit/0b649bc4a7ad0d21db2a5fb2b971f84c5c9e3680) by Klemen Berkovic).
- Added fixes for new Algorithm interface ([fa78942](https://github.com/NiaOrg/NiaPy/commit/fa78942d3e6ee2c8faf6cd8352fa7d43dd88c8de) by KlemenLapTop).
- Added fixes for new interface with genrator ([02f6ef1](https://github.com/NiaOrg/NiaPy/commit/02f6ef103c8db6db2c3e4de97b2161d6a28a9b60) by KlemenLapTop).
- Added fixes for new interface ([f70b0ea](https://github.com/NiaOrg/NiaPy/commit/f70b0ea047357f0d8830f56f2854fb5059be38e7) by KlemenLapTop).
- Added fixes to main interfaces so now we use generator ([2201eb3](https://github.com/NiaOrg/NiaPy/commit/2201eb374ef1a9ec8997c08fc971692900387ae2) by KlemenLapTop).
- Added fixes for yiealding and population initialization ([3c759ed](https://github.com/NiaOrg/NiaPy/commit/3c759ed26d1a849c3675cc37afd834b91d1cf825) by KlemenLapTop).
- Added fix for maximization ([468e040](https://github.com/NiaOrg/NiaPy/commit/468e0407685d1a0bf5d529cab41654629dea252a) by KlemenLapTop).
- Added some fixes ([709fca0](https://github.com/NiaOrg/NiaPy/commit/709fca0cdd170db451685139f4e5aa726a66877a) by Klemen_HomeHome_Home).
- Added fix based on tests ([a0befa8](https://github.com/NiaOrg/NiaPy/commit/a0befa83fb2ce426f27ba39916cce9b5a5802aa9) by Klemen_HomeHome_Home).
- Added new alogithm ([1257d52](https://github.com/NiaOrg/NiaPy/commit/1257d52219afe2fee4c122e85f48b3c3cb58c609) by Klemen Berkovic).
- Added pylint fixes ([fe2a83b](https://github.com/NiaOrg/NiaPy/commit/fe2a83b697736568a32d4c4a813254e0bc4edd23) by Klemen).
- Added new task and fix of parameters for DE algorith ([7897e7b](https://github.com/NiaOrg/NiaPy/commit/7897e7bc4ff7fe7c27a5431280390707af4ce4c6) by Klemen Berkovic).
- Added missing files ([d1d2c74](https://github.com/NiaOrg/NiaPy/commit/d1d2c745aeeb09f9329b9e3f219235970c15c4fa) by Klemen Berkovic).
- Added fixes for some algoritms ([64357ae](https://github.com/NiaOrg/NiaPy/commit/64357ae450ee2659d353a503e8438aeed81c07eb) by Klemen Berkovic).
- add scandir dev dependency (#176) ([e2b9f76](https://github.com/NiaOrg/NiaPy/commit/e2b9f76059b1aa408274c552519d5943bdf9fa6c) by Grega Vrbančič).
- Added pydocstyle fixes ([f8c2da9](https://github.com/NiaOrg/NiaPy/commit/f8c2da93fb69388f2e01111618272b4c30a53a81) by Klemen).
- Added missing space between operator ([224b2c4](https://github.com/NiaOrg/NiaPy/commit/224b2c48d6093981dae3290cf817a7e0a65b1f3d) by Klemen).
- Added new fixses for pylint ([038d95e](https://github.com/NiaOrg/NiaPy/commit/038d95ed5f6aee10a66003d237620185912b695f) by Klemen).
- Added small fixes for pycodestyle ([fc7ba6c](https://github.com/NiaOrg/NiaPy/commit/fc7ba6c48ae1c8de18193d315d8b45e4d6e291ed) by Klemen).
- Added fixes for pylint errors and warnings ([63569ae](https://github.com/NiaOrg/NiaPy/commit/63569ae90d9b44357fafdc20a666a973ab5d210f) by Klemen).
- Added fixes for new algorithms ([f98d68d](https://github.com/NiaOrg/NiaPy/commit/f98d68dd0efd8978db635abcbf2dc2ddca8cbc35) by Klemen).
- Added CS algorithm and test for this algorithm ([c16ad16](https://github.com/NiaOrg/NiaPy/commit/c16ad16110ec981b0ba0b315c2caf6e13e29f33c) by Klemen Berkovic).
- Added new CRO algorithm with tests for this algorithm ([5c5a885](https://github.com/NiaOrg/NiaPy/commit/5c5a885267cfe6664fd9a8d3ca51199a0a5c665b) by Klemen Berkovic).
- Added iterations counter to some of the algorithms ([08dfff6](https://github.com/NiaOrg/NiaPy/commit/08dfff60d9c4fe7d68e9d431f6ff9358e7781442) by Klemen).
- Added fixes for stopping conditions ([c7ee5be](https://github.com/NiaOrg/NiaPy/commit/c7ee5be49be552f528c6e7a7ce46c55e425c1215) by Klemen).
- Added stopping conditions ([6fc77f9](https://github.com/NiaOrg/NiaPy/commit/6fc77f9597762ebeac51d9274c10bda712768b3e) by Klemen).
- added package ([26f6196](https://github.com/NiaOrg/NiaPy/commit/26f61962747a24e2a81efdecc8deb5fc5aa928bf) by firefly-cpp).
- added mfo to readme ([a05c979](https://github.com/NiaOrg/NiaPy/commit/a05c9799ac4ce3fb2ff0f0893f2bf7087977f536) by kivancguckiran).
- added moth flame optimizer ([8cd6586](https://github.com/NiaOrg/NiaPy/commit/8cd6586a24630cd206fe73b8984edc2589abfa3e) by kivancguckiran).
- Add conda recipe ([27d19af](https://github.com/NiaOrg/NiaPy/commit/27d19af26186be27ba0fb09059e210e13fb3dd1b) by GregaVrbancic).
- Added new tests ([0e36e41](https://github.com/NiaOrg/NiaPy/commit/0e36e41abc49a37fa6cece5895cb714a86c5e537) by Klemen).
- Added python 3.7 environment to build systems ([cd372af](https://github.com/NiaOrg/NiaPy/commit/cd372afa940ce162cb7245e6ca3de646c5a6b435) by Klemen).
- Added dependencie for python environment ([887ee7b](https://github.com/NiaOrg/NiaPy/commit/887ee7b53cff07537cc52665cf00544dbe162f3c) by Klemen).
- Added dependecies ([376620f](https://github.com/NiaOrg/NiaPy/commit/376620ff105262568d4847f30d821b0a27384098) by Klemen).
- Added fixes for algorithms and added new tests ([56eba2a](https://github.com/NiaOrg/NiaPy/commit/56eba2a11d0249f9080334d0a9b63a27f0e8de67) by Klemen).
- Added authos for new algorithms and some algorithm fixes ([464efad](https://github.com/NiaOrg/NiaPy/commit/464efad069820d245a453c58fd871eadfff0c504) by Klemen).
- Added new interfaces for scaling the task ([fcc03ac](https://github.com/NiaOrg/NiaPy/commit/fcc03ac9036ea2773f5dadab5766a41dd8f2dcef) by Klemen).
- Added fixes for algorithms and new implementations of new algorithms ([feaf5bf](https://github.com/NiaOrg/NiaPy/commit/feaf5bfc4c29eb45894057f4d208cc0e65551640) by Klemen).
- Added new test cases ([a0ad8da](https://github.com/NiaOrg/NiaPy/commit/a0ad8da5e48595a8fcb39c61ea2c08e0298f244f) by Klemen).
- Added tests ([6f7b8fa](https://github.com/NiaOrg/NiaPy/commit/6f7b8fa80db5a76f5e9882e7cc10b529c96c3994) by Klemen).
- Added multiple seed option ([fc29c13](https://github.com/NiaOrg/NiaPy/commit/fc29c1301b534a11c182f366ae7076e20a4d1b38) by Klemen).
- Added implementation of hybrid algorithm ([35745e3](https://github.com/NiaOrg/NiaPy/commit/35745e35e84004179346c72c988171c1ffd7d30b) by Klemen).
- Added names of benchmarks ([16e0f40](https://github.com/NiaOrg/NiaPy/commit/16e0f400b5a0134edc7bde77566c7fe38092ed3a) by Klemen).
- Added fix for version testing ([079ca9b](https://github.com/NiaOrg/NiaPy/commit/079ca9bab6129b0074258962ad9db666f4b0efd9) by Klemen).
- Added new benchmark functions and added fixes ([774c9a8](https://github.com/NiaOrg/NiaPy/commit/774c9a8f423ef8e73f075195486e6c1255f66f7e) by Klemen).
- Added new Hybrid algorithms ([b6c50ed](https://github.com/NiaOrg/NiaPy/commit/b6c50edb526cfc37663f43e56f1599e2df28c876) by Klemen).
- Added fixes for new location of argparser ([2008541](https://github.com/NiaOrg/NiaPy/commit/2008541853a88ace0ff40da752f84230f3ee82c1) by Klemen).
- Added interface static method for getting name ([e5ff6e6](https://github.com/NiaOrg/NiaPy/commit/e5ff6e6e72a18f499dda8d57fcbb1b0f1e5b895e) by Klemen).
- Added algorithm fix and fix cli parser ([eb14da1](https://github.com/NiaOrg/NiaPy/commit/eb14da1bf6464cf02533b56f642dc2456c177cf6) by Klemen).
- Added CEC2014 and CEC2015 competitions ([89b952e](https://github.com/NiaOrg/NiaPy/commit/89b952e5674bd4c19ac71a8671d57ced5837ab32) by Klemen).
- added test algorithm ([f327d79](https://github.com/NiaOrg/NiaPy/commit/f327d79ed13c5003d7abffa40aefb7f1b5323219) by Klemen).
- Added cec14 data and test functions ([8a80036](https://github.com/NiaOrg/NiaPy/commit/8a80036957c7b80ceaa833ad45a3677a8c9d8627) by Klemen).
- Added full implementation of CMA-ES ([c6f3dcc](https://github.com/NiaOrg/NiaPy/commit/c6f3dcc11888d94cb9f1b58c2ee8567b7b9a61f4) by Klemen).
- Added CMA-ES algorithm ([62b33b5](https://github.com/NiaOrg/NiaPy/commit/62b33b59dd15f78aec3871b20a7a4b6c277ac43d) by Klemen).
- Added run example for simulated annealing ([e7e6888](https://github.com/NiaOrg/NiaPy/commit/e7e68880c3d929a76711370e3490eb9b04b8d90e) by Klemen).
- add docs dependency ([5078413](https://github.com/NiaOrg/NiaPy/commit/5078413d5e0d324b0db9a985c5db5d1d35830891) by GregaVrbancic).
- add missing dependences in Pipfile. add documentation section in the docs. add other algorithms packackage to the documentation ([753636d](https://github.com/NiaOrg/NiaPy/commit/753636db504df615c2c1d9285f9af035115de4fa) by GregaVrbancic).
- Added new ASO algorithm and added fix for FA algorithm ([78ccfd0](https://github.com/NiaOrg/NiaPy/commit/78ccfd046ed873de5f41f05db70bc68e643eae23) by Klemen).
- Added dependencies for coverage ([d3e9181](https://github.com/NiaOrg/NiaPy/commit/d3e91818ed5c80ef6f3ff2c0e1ad96c22be85602) by Klemen).
- added coverage dependencies ([4297bfd](https://github.com/NiaOrg/NiaPy/commit/4297bfd1b015c51bfd654846e7728718fa9e824c) by Klemen).
- Added Gravitational search algorithm ([88821a2](https://github.com/NiaOrg/NiaPy/commit/88821a28b5407aebe1a55517b629576c00d3c3c8) by Klemen).
- Added new examples. ([3706b6b](https://github.com/NiaOrg/NiaPy/commit/3706b6bfb6e88e534782f166e96959f1d1254ce0) by Klemen).
- Added fixses for ES1p1 algorithm for python2 ([d087755](https://github.com/NiaOrg/NiaPy/commit/d0877559fca014ffd41dff4e671a73e9e6494c5e) by Klemen).
- Added new dependencies and some Makefile fixes ([6e20425](https://github.com/NiaOrg/NiaPy/commit/6e204253d42f3660424b4dd001b1752ad6fb1c68) by Klemen).
- Added new tests and code style fix ([93f4cfe](https://github.com/NiaOrg/NiaPy/commit/93f4cfe474351a06ce530dc909a5b49b0bf7db34) by Klemen).
- Added jde with population reduction ([6c0a21f](https://github.com/NiaOrg/NiaPy/commit/6c0a21f3c65790e43da3cf531bfe299bc75f9947) by Flyzoor).
- Added implementation of MTSv1 algorithm ([3c9295a](https://github.com/NiaOrg/NiaPy/commit/3c9295a32d7753ae02c4bb4352687de9baf2b3a8) by Klemen).
- added to list of Contributors ([efdc701](https://github.com/NiaOrg/NiaPy/commit/efdc7015be8e5b005a38195b91863e903bbc196a) by Flyzoor).
- added IHC and SA algorithms ([f1d780d](https://github.com/NiaOrg/NiaPy/commit/f1d780deea83535de0fc3729551089cb4e18a78d) by Flyzoor).
- Added hillclimb and simulated anealing ([bfcc001](https://github.com/NiaOrg/NiaPy/commit/bfcc001a8e2ef5c348d2c91f3ee74721c0c5e97a) by jan.popic).
- Added MTS algorithm ([f25d3c3](https://github.com/NiaOrg/NiaPy/commit/f25d3c3cc50b5a16d25e34d2fd440fa9cadd5bc1) by Klemen).
- Added new NMM algorithm ([bbdb2e2](https://github.com/NiaOrg/NiaPy/commit/bbdb2e2276d823b7dafaffb96ff9fe0fd62e9137) by Klemen).
- Added new tests, fixes for pylint and fixes for algorithms ([b444b9f](https://github.com/NiaOrg/NiaPy/commit/b444b9fea9127e595e7206f97e3a9dee1ae47803) by Klemen).
- Added new dymFWA algorithm ([cfb739b](https://github.com/NiaOrg/NiaPy/commit/cfb739bd5247aa14fb6de7bc00061fbdbc89635e) by Klemen).
- Added new algorithm FWA and EFWA ([5413454](https://github.com/NiaOrg/NiaPy/commit/5413454623221f3cae325b1c7e66dd53c5fc09f7) by Klemen).
- Added matlab code implementation for KH algorithm ([414d523](https://github.com/NiaOrg/NiaPy/commit/414d523ce5a0b9c0db1f9aaa889c64b1ae209dd6) by Klemen).
- Added new fixes and implementation from matlab. ([f60645b](https://github.com/NiaOrg/NiaPy/commit/f60645b48fac85ed977b5b5a99fb186b8683a075) by Klemen).
- Added random generators to Algorithm ([65c200f](https://github.com/NiaOrg/NiaPy/commit/65c200f1ec416d00771e62694fb6443d2b1e73eb) by Klemen).
- Added Krill herd alogrithm ([9a088ff](https://github.com/NiaOrg/NiaPy/commit/9a088ffba4e10b706d22cb2021f3abf5cfe0dca6) by Klemen).
- Added option for maxsimization of objective function ([1b0ef65](https://github.com/NiaOrg/NiaPy/commit/1b0ef65d4b9aa3212d2107884b4af182087cede0) by Klemen).
- Added new  examples in benchmark functions ([78a604e](https://github.com/NiaOrg/NiaPy/commit/78a604ee3ad4936c35b244e6684af14e96077989) by Klemen).
- Added new test function and tests for them ([20a8a00](https://github.com/NiaOrg/NiaPy/commit/20a8a008082d9748734108af6f5144a08bfca616) by Klemen).
- Added some new selection operators for GA ([8d9d998](https://github.com/NiaOrg/NiaPy/commit/8d9d9982bd64933a8167d821dc2d8aec95ed8c7d) by Klemen).
- Added new test funcitons ([54d3185](https://github.com/NiaOrg/NiaPy/commit/54d3185941b30caf5d20842d79f80d6aa7b39a41) by Klemen).
- Added Glowworm Swarm Optimization algorithm with fixes ([4a80bcd](https://github.com/NiaOrg/NiaPy/commit/4a80bcd18bfcf74d0befb4692172d22a27df8146) by Klemen).
- Added new algorinh SCA and added some fixes for tests ([3439628](https://github.com/NiaOrg/NiaPy/commit/3439628e300f72c3f5c8fba3ceee33a26f875910) by Klemen).
- Added new class for population idividual ([7fe2385](https://github.com/NiaOrg/NiaPy/commit/7fe2385f1f6d7e9cacdd933843a622f9285e3457) by Klemen).
- Added Evolution Strategy algorith ([0076a37](https://github.com/NiaOrg/NiaPy/commit/0076a37469918088b3ac06622170a32d46f9b41f) by Klemen).
- Added new task for ploting and printing solutions of the algorithm run ([c305277](https://github.com/NiaOrg/NiaPy/commit/c305277ff4df90cc5541250abc9f6422d4beb247) by Klemen).
- Added MKEv3 algorithm and new tests ([45ed378](https://github.com/NiaOrg/NiaPy/commit/45ed3782017769ed6fb6234055ebfe9607324c53) by Klemen).
- added some mkev3 implementaation ([3c3bcb5](https://github.com/NiaOrg/NiaPy/commit/3c3bcb55fb2c1b8075ea973951978595b2910745) by Klemen).
- Added new algorithm ([9b38024](https://github.com/NiaOrg/NiaPy/commit/9b380244f3a3a7586f88d0b535a234246bc478e2) by Klemen).
- Added new mutation stategy for DE algorithm. ([da61277](https://github.com/NiaOrg/NiaPy/commit/da61277bc64ed50c4fc8e222318bf0fc62886251) by Klemen).
- Added new interface implementation ([dfa20de](https://github.com/NiaOrg/NiaPy/commit/dfa20de2584e100d99fbe75bca466e5857577b48) by Klemen).
- Added Algorithm implementation to ArtificialBeeColonyAlgorithm and test fixes ([4da4f79](https://github.com/NiaOrg/NiaPy/commit/4da4f791a1b39996782c8b2c2d530f4ec2dd7867) by Klemen).
- Added pylint disable settings ([7787e53](https://github.com/NiaOrg/NiaPy/commit/7787e5395068b8ea779ff238f6b2243737841b3b) by Klemen).
- Added new benchmark functions and test for new benchmark functions ([4298ef7](https://github.com/NiaOrg/NiaPy/commit/4298ef786936bd758456232b52dae8b096540d1a) by Klemen).
- Added new alogorithms to algorithm factory ([bb88610](https://github.com/NiaOrg/NiaPy/commit/bb88610cd14658030fe949df6b68ae48aac1be9d) by Klemen).
- Added new algorih with run example and tests for the algorithm ([8ccb4ef](https://github.com/NiaOrg/NiaPy/commit/8ccb4ef1eb6599da542f1f5622e0ac0c8802989f) by Klemen).
- Added camel algorithm with run example and tests for the algorithm ([5aefddd](https://github.com/NiaOrg/NiaPy/commit/5aefdddad5858bc2a7c8aa34ed516ceb9827fa82) by Klemen).
- Added new algoritm interface, added new test class and added new commiters ([fc8b5a1](https://github.com/NiaOrg/NiaPy/commit/fc8b5a11ff48213a67421009e92f59d86dfcd4d8) by Klemen).
- Added visualization for run_fa.py ([3c55ba9](https://github.com/NiaOrg/NiaPy/commit/3c55ba9f6cf7fda8c87127aab92fafd2dba591b6) by rhododendrom).

### Fixed

- Fixed flake8 versions ([85f1531](https://github.com/NiaOrg/NiaPy/commit/85f1531dfc4f2816ff5d418bf85febb0b8fe2e0b) by zStupan).
- Fix error loa.py ([ef77b5e](https://github.com/NiaOrg/NiaPy/commit/ef77b5e62cb867db910dc0695a0ca0711876b791) by AljoM).
- Fixed bug ([4e9afb4](https://github.com/NiaOrg/NiaPy/commit/4e9afb4a601303482a2296d5943fb0058f8a1934) by zStupan).
- Fixed csendes function. ([8b0c2d8](https://github.com/NiaOrg/NiaPy/commit/8b0c2d8ff16b1c9243424282c60f52c43a790974) by zStupan).
- fixed docs ([cb40a46](https://github.com/NiaOrg/NiaPy/commit/cb40a460d88c11981f6a0346c84be7170292b8c8) by zStupan).
- fixed maximization ([ba3d8aa](https://github.com/NiaOrg/NiaPy/commit/ba3d8aaf567a3e7333aa8b072748ae39d6516e20) by zStupan).
- Fixed Maximization (#329) ([a8efe76](https://github.com/NiaOrg/NiaPy/commit/a8efe76bbab1293d2d2876262acd29290fdd97b7) by zStupan).
- Fix typo in jade.py (#324) ([616b4eb](https://github.com/NiaOrg/NiaPy/commit/616b4eb0b45b9e429088157d3ea823e19f86e888) by Ikko Ashimine). Co-authored-by: Grega Vrbančič <grega.vrbancic@gmail.com>
- Fix detection of two digit Python version ([da2924f](https://github.com/NiaOrg/NiaPy/commit/da2924f57a88dd1e13e882eae23d82f2afa024a1) by Tomas Hrnciar).
- Fixed import error. ([09a6e7f](https://github.com/NiaOrg/NiaPy/commit/09a6e7f9c1d55788864bf962fc08ce596d000862) by zStupan).
- fixed linter errors ([bd75cf6](https://github.com/NiaOrg/NiaPy/commit/bd75cf656d66cf34a1825bcde3d908298800dfb7) by zStupan).
- fixed imports ([ff1317a](https://github.com/NiaOrg/NiaPy/commit/ff1317a832a3da34ab9cc9e89e7d9f217295f745) by zStupan).
- fixed error in _is_main_process_or_thread ([9f086db](https://github.com/NiaOrg/NiaPy/commit/9f086db4b37d6776b7496a0857da20412e9aed2b) by zStupan).
- fixed linting error ([716bace](https://github.com/NiaOrg/NiaPy/commit/716baceb6b88222d02f1a853a076d4671955f3cd) by zStupan).
- fixed run method ([1613f5e](https://github.com/NiaOrg/NiaPy/commit/1613f5ea883ef952907def626814f98dd30236b0) by zStupan).
- Fix flake8 Linting ([75f4029](https://github.com/NiaOrg/NiaPy/commit/75f40298b8506a276ed96918f8e4502ffb67392d) by Francisco J. Solis).
- Fixed ASO warnings ([7dc6d55](https://github.com/NiaOrg/NiaPy/commit/7dc6d55d0674c100a4aa0bc054264e65410dc1bd) by Francisco J. Solis).
- Fixed JADE algorithm ([c31a243](https://github.com/NiaOrg/NiaPy/commit/c31a243a5aa1e6b570ca49827e0d3b9733caa87e) by Francisco J. Solis).
- Fixed FA warnings ([e5c753f](https://github.com/NiaOrg/NiaPy/commit/e5c753fc496e5cd9da0f8023cf393e69a0349881) by Francisco J. Solis).
- Fixed ES warnings ([00aa68b](https://github.com/NiaOrg/NiaPy/commit/00aa68b7e251448c7c8bbe174fcf9ea3c047d020) by Francisco J. Solis).
- Fixed bug in Algorithm.runYield (#295) ([fed55ba](https://github.com/NiaOrg/NiaPy/commit/fed55bacb48e94351cdc7feca168e986beb575e9) by zStupan).
- Fixed BFOA implementation ([1bd84b9](https://github.com/NiaOrg/NiaPy/commit/1bd84b9517fb0993a030bd654a531936c06da752) by zStupan).
- Fixed spelling mistake in BFOA test ([194117d](https://github.com/NiaOrg/NiaPy/commit/194117dc3d9c61bcdd0dcac262a430ff2cc4eaf0) by zStupan).
- Fixed bug in AlgorithmTestCase.test_algorithm_run method where test would fail if nGEN or nFES were provided as arguments ([cffd57e](https://github.com/NiaOrg/NiaPy/commit/cffd57e8f331ffeb7b00c3cc63493f9aca0c7706) by zStupan).
- fix dependecy problems ([29440ba](https://github.com/NiaOrg/NiaPy/commit/29440baf26655d002a3b8877d3c6d7b0b9376c0a) by Grega Vrbančič).
- Fixed some LaTeX formulas (#279) ([d362d8c](https://github.com/NiaOrg/NiaPy/commit/d362d8cb051fc69b9a199cfba7f754c370c1006a) by sisco0).
- Fixed some latex related errors ([e929187](https://github.com/NiaOrg/NiaPy/commit/e92918779221b1f61728178d04b3f85a87d2687e) by Francisco J. Solis-Munoz).
- Fixing issues related to tests at infinity benchmark and NPAging DE. (#267) ([cea3b5f](https://github.com/NiaOrg/NiaPy/commit/cea3b5f1917a60cc39b4ac5552e58524a53dbe97) by sisco0).
- Fixing proportional function for ANpDETestCase ([365c24e](https://github.com/NiaOrg/NiaPy/commit/365c24e47bc52260c42f0e0b619f29b13a443996) by Francisco J. Solis-Munoz).
- Fix setup.py io ([b53a41f](https://github.com/NiaOrg/NiaPy/commit/b53a41f168b35a867a2569f7ad3e9856e1922c62) by Grega Vrbančič).
- Fix encoding issue ([cc4ce62](https://github.com/NiaOrg/NiaPy/commit/cc4ce627ca5881560569b2108c609560dbe62878) by Grega Vrbančič).
- Fix build_description, update README.rst ([d9be406](https://github.com/NiaOrg/NiaPy/commit/d9be406dd0e35016d9dbc475b5ba7bf4190122c9) by Grega Vrbančič).
- Fix ([0c877b3](https://github.com/NiaOrg/NiaPy/commit/0c877b3d818dde8673f5abaff7df752c18fcf2bb) by Grega Vrbančič).
- Fix typo ([1c81db5](https://github.com/NiaOrg/NiaPy/commit/1c81db55f0afa7993bd0b7ff6d1aa03f7279ef0b) by Grega Vrbančič).
- Fix runner exports (#254) ([fbcd30b](https://github.com/NiaOrg/NiaPy/commit/fbcd30b9f10e0c9d3378b0cc3db339e31e743ffb) by Grega Vrbančič).
- Fix GWO maximization ([19a69bb](https://github.com/NiaOrg/NiaPy/commit/19a69bb5e39db9d6a853ac34544734dbc1043b21) by Grega Vrbančič).
- Fix docs styles ([70589cc](https://github.com/NiaOrg/NiaPy/commit/70589cc2139d8ee75af6192940ccee3566a52665) by Grega Vrbančič).
- Fix algorithm utility to work with python2 and add tests ([b69dda7](https://github.com/NiaOrg/NiaPy/commit/b69dda740b5be4c7b239028d18ca79ac3dc4a869) by Grega Vrbančič).
- Fix for python 2.7 ([40ab52f](https://github.com/NiaOrg/NiaPy/commit/40ab52f8e3421bbab54a70039ca7e45e81793afb) by Klemen@Haxor).
- Fix unpacking issue ([a93dbeb](https://github.com/NiaOrg/NiaPy/commit/a93dbeb25971c7e5c260791f775ebdea74a7af64) by Grega Vrbančič).
- Fix python2 benchmark instance check ([089ebf7](https://github.com/NiaOrg/NiaPy/commit/089ebf73bccf9c20f0b158f7a7c243fe39f00ca2) by Grega Vrbančič).
- Fix issue with syntax error for python 2.7, add compatibility layer for queue ([d241fe9](https://github.com/NiaOrg/NiaPy/commit/d241fe99f5eeaaa2be8898310252a4f9412873ad) by Grega Vrbančič).
- Fix publish workflow (#236) ([71dfdfb](https://github.com/NiaOrg/NiaPy/commit/71dfdfbd00a4f9bdcead3d7ee243d60e545370c7) by Grega Vrbančič).
- Fix pypi README (#235) ([fa49027](https://github.com/NiaOrg/NiaPy/commit/fa490270df57827b74acd05305c9ceefb071dda8) by Grega Vrbančič).
- Fix bump2version (#234) ([ba42770](https://github.com/NiaOrg/NiaPy/commit/ba427700c17742a9930a721dcaacebcd9a8ec118) by Grega Vrbančič).
- Fix bump2version configuration ([6c73cbc](https://github.com/NiaOrg/NiaPy/commit/6c73cbcfda11539f2bc588793f8d32145ac92a55) by Grega Vrbančič).
- Fix for MTS algorihm for new interface ([d987ec9](https://github.com/NiaOrg/NiaPy/commit/d987ec90565382187e2fcce2f79b81caa69299c1) by Klemen@Haxor).
- Fixes comments in runner.py (#225) ([749dcdb](https://github.com/NiaOrg/NiaPy/commit/749dcdbdc8e08b1bc21ee68d6ac9091eab410f8b) by Grega Vrbančič). Related issues/PRs: [#211](https://github.com/NiaOrg/NiaPy/issues/211), [#211](https://github.com/NiaOrg/NiaPy/issues/211)
- fix comment. replace mutation and crossover with uniform one. (#223) ([ac3fd06](https://github.com/NiaOrg/NiaPy/commit/ac3fd06327018bffa3d1723fe80110d376372939) by Grega Vrbančič).
- fix runner nRuns issue (#222) ([aa984fa](https://github.com/NiaOrg/NiaPy/commit/aa984faf14774a93236c7ef6dd52f9b10d25038c) by Grega Vrbančič).
- Fixed unused import. ([5b1db5e](https://github.com/NiaOrg/NiaPy/commit/5b1db5e5f68512ad0414d4f165f131471fe22ffd) by RokPot).
- fix setup.py ([2999557](https://github.com/NiaOrg/NiaPy/commit/29995577608eeb48a4dd0d1becbfe81a014625a3) by Grega Vrbančič).
- fixed example ([0588f22](https://github.com/NiaOrg/NiaPy/commit/0588f228691a6ae32450319076abb1b1d08d8326) by firefly-cpp).
- Fixes (#203) ([a40ac08](https://github.com/NiaOrg/NiaPy/commit/a40ac08a4c06a13019ec5e39cc137461884928b0) by Klemen).
- fix pyup config ([fc300f0](https://github.com/NiaOrg/NiaPy/commit/fc300f05bd68cd800573afd6f96e6e0399fa6103) by Grega Vrbančič).
- fixed test and replaced todo ([d635cca](https://github.com/NiaOrg/NiaPy/commit/d635cca702578e3eaa462bbbd43d93b86613bf3b) by Luka).
- Fixes ([871bc4e](https://github.com/NiaOrg/NiaPy/commit/871bc4eec4fb036ac5009080a7ba4bf5b1e0347b) by KlemenLapTop).
- fix contributors table ([fd4ba4b](https://github.com/NiaOrg/NiaPy/commit/fd4ba4b85d512fbe29a900da7e08c4cd58a35aaf) by Grega Vrbančič).
- Fixed some DE algorithms ([522b191](https://github.com/NiaOrg/NiaPy/commit/522b19176ef2c0986bdcc8da15126d6283d6b722) by Klemen Berkovic).
- Fix for pylint for python 3.7 ([fb8339f](https://github.com/NiaOrg/NiaPy/commit/fb8339fa6a7dec336ae025cf5fdfd698d43e4d21) by Klemen).
- Fixes for pydocstyle ([7cc574e](https://github.com/NiaOrg/NiaPy/commit/7cc574e4e1438e52f46ab767c81c252e719d0d36) by Klemen).
- Fixes for pylint ([d308ec7](https://github.com/NiaOrg/NiaPy/commit/d308ec7e1dbb5039c1639fe61948b55891aaa539) by Klemen).
- fix scrutinizer python version ([22a09b2](https://github.com/NiaOrg/NiaPy/commit/22a09b2f4cfeedb4082b71cc7d6879804fe667dc) by Grega Vrbančič).
- fix dependency issue for matplotlib on python 2.7.* ([6914538](https://github.com/NiaOrg/NiaPy/commit/6914538bf60b874129707d34988fcf7234d82263) by Grega Vrbančič).
- fix dependency issue with matplotlib ([7329cf9](https://github.com/NiaOrg/NiaPy/commit/7329cf9d2e9c6b014608ae9ad922caadbaa8f6a1) by Grega Vrbančič).
- fix dependencies versions. version bump to 2.0.0rc4 ([9e12d63](https://github.com/NiaOrg/NiaPy/commit/9e12d632a32b24c24652627d65a141f956050e2f) by Grega Vrbančič).
- fix travis.yml ([7f8f35e](https://github.com/NiaOrg/NiaPy/commit/7f8f35efcc0c376880bd443eae1f7106ae53ab0d) by Grega Vrbančič).
- fix travis config for python 3.7 ([0d92488](https://github.com/NiaOrg/NiaPy/commit/0d92488ced9b6eada3e6408ed54c955d200f7c82) by Grega Vrbančič).
- fix meta.yaml to build generic  anaconda package ([953432e](https://github.com/NiaOrg/NiaPy/commit/953432e078d7714be663f8b06d680ccecd776493) by Grega Vrbančič).
- fixes recipe. add envs for ci tests. etc ([b165b73](https://github.com/NiaOrg/NiaPy/commit/b165b73c906cf19abceef94ca458848f23d12e6b) by Grega Vrbančič).
- Fixes for return when stopping criteria when searching for maxima of problem ([1344f58](https://github.com/NiaOrg/NiaPy/commit/1344f58764785f0d19dac9c0e82117badc57482b) by Klemen).
- Fixed issue where worse conditions are accepted. ([c82f43e](https://github.com/NiaOrg/NiaPy/commit/c82f43ea53c49ea916c5d27373d5d02b4f3e32ca) by kivanc guckiran).
- Fix for random number ([8c430c9](https://github.com/NiaOrg/NiaPy/commit/8c430c97a1b91a2a06c544d6a1ad22dfde8ce0e2) by Klemen).
- Fixes for structure change ([a2f7a02](https://github.com/NiaOrg/NiaPy/commit/a2f7a026d6a7f83c2604ee20abb505ce40c0a0ca) by Klemen).
- Fixes for CMA-ES ([9a0052b](https://github.com/NiaOrg/NiaPy/commit/9a0052bf7751f4e39a2d7999372cdfc18263eb49) by Klemen).
- Fix for tabu search ([435fa44](https://github.com/NiaOrg/NiaPy/commit/435fa44f328514bcf31735f6aa0dc4f42eccffc0) by Klemen).
- Fix for simulated annealing algorithm ([8d29ca4](https://github.com/NiaOrg/NiaPy/commit/8d29ca495d977611b0fa60f2037c035676adf9ee) by Klemen).
- Fixed readme and added Tabu search algorithm ([fd030c7](https://github.com/NiaOrg/NiaPy/commit/fd030c7b153ef267222de3d76fd5cce303cae944) by Klemen).
- fix rtd conf ([63544aa](https://github.com/NiaOrg/NiaPy/commit/63544aa8e1bb6c097bcae0d26fa16d8861a8dfca) by GregaVrbancic).
- fix pipfile ([91e6100](https://github.com/NiaOrg/NiaPy/commit/91e6100dec6ada52b7ecd4d047b863cddba44678) by GregaVrbancic).
- fix codestyle ([69e1cea](https://github.com/NiaOrg/NiaPy/commit/69e1ceaeb22dd3fc781f547e199b51943688717d) by GregaVrbancic).
- fix documentation comments to render properly in algorithms package ([bb846c4](https://github.com/NiaOrg/NiaPy/commit/bb846c41d4b103cae5c09b26375c307de074af1d) by GregaVrbancic).
- fixed formating of benchmark comments to properrly render documentation. ([bfc20d1](https://github.com/NiaOrg/NiaPy/commit/bfc20d177cf1a340de935eddb286ea02527548e4) by GregaVrbancic).
- fix dependencies listing in docs ([0883374](https://github.com/NiaOrg/NiaPy/commit/08833745ef1b63d6ff0040496d8a858a2a745863) by GregaVrbancic).
- Fix for dynFWA and added new dynFWA-G algorithm ([4945793](https://github.com/NiaOrg/NiaPy/commit/494579346032d0c2e74105770e87a053d730d056) by Klemen).
- Fixes for Gravitational search algorithm ([6425225](https://github.com/NiaOrg/NiaPy/commit/64252257b130a810f83682a53fd17b9a7972d338) by Klemen).
- Fix for ES(1+ 1) and moved new implementation of jDE ([50c64d0](https://github.com/NiaOrg/NiaPy/commit/50c64d0dd43ac4b5fdb5fdf6a80204f17a9d6a25) by Klemen).
- Fix of NMM algorithm ([4be9921](https://github.com/NiaOrg/NiaPy/commit/4be9921b62685472263ee70019bbf802001c49ed) by Klemen).
- Fix KH ([ec9e0d4](https://github.com/NiaOrg/NiaPy/commit/ec9e0d42e02c298016654beea5e2e96588bfdfb1) by Klemen).
- Fixes for KH algorithm ([13138b9](https://github.com/NiaOrg/NiaPy/commit/13138b9944fa992fb16645087cfc08f667032b4e) by Klemen).
- Fixed problem type usage in code ([5950feb](https://github.com/NiaOrg/NiaPy/commit/5950feb4b10a5a6d4f5ed5912f5cca3cc28d7014) by Klemen).
- Fixes for ES algorithms ([a0a377b](https://github.com/NiaOrg/NiaPy/commit/a0a377b7f586dd82a25525387347b661497e6330) by Klemen).
- Fixed problem in SCA algorithm, added beter solution fixing method ([ce83ad3](https://github.com/NiaOrg/NiaPy/commit/ce83ad30de6d81647c9e672ab95a91d7f9ff6c81) by Klemen).
- Fixes for GA algorithm. ([4b1229b](https://github.com/NiaOrg/NiaPy/commit/4b1229b23c542aa4c734cdead502305d8f3a05d7) by Klemen).
- Fix updating current position for particles in MKE algorithm ([32edd7e](https://github.com/NiaOrg/NiaPy/commit/32edd7e38849d4fa8083a7839108e27418d0efeb) by Klemen).
- Fixed DE algorithm and full implementation of mutational strategys ([1fddef9](https://github.com/NiaOrg/NiaPy/commit/1fddef95a7fb60dd1187afd60f51a7e82d38a6be) by Klemen).
- Fixes for pylint tests ([8550edd](https://github.com/NiaOrg/NiaPy/commit/8550edd764190086dd4934e2d2650bb7df5fa712) by Klemen).
- Fixes for pycodestyle ([c08c5b0](https://github.com/NiaOrg/NiaPy/commit/c08c5b019f4413bf4c5155e1620b78b8ca9ac8ce) by Klemen).
- fix failing build ([a20a84f](https://github.com/NiaOrg/NiaPy/commit/a20a84f0cba5d64df1f57d6bb88d828cdd0e827e) by GregaVrbancic).
- Fixed DE evaluations counter ([2ee5a31](https://github.com/NiaOrg/NiaPy/commit/2ee5a31a73d4a78b7386bbb1d3d35cc17cdf0a53) by Uroš Mlakar).
- Fix renamed PyPI package ([9eab232](https://github.com/NiaOrg/NiaPy/commit/9eab232f64bd2f0337ba874e9bb382db0b51cb8a) by Jace Browning).

### Changed

- Changed package name to lowercase ([3bb1286](https://github.com/NiaOrg/NiaPy/commit/3bb12864f5e68b4a7d202ce58ca9e228216e7a90) by zStupan).
- changed source of random generation, tests added ([0a23957](https://github.com/NiaOrg/NiaPy/commit/0a239575225a5b35c8e68e491f84840b84efe952) by Luka Pečnik).
- Changed usage of print to logger printing ([8f86c41](https://github.com/NiaOrg/NiaPy/commit/8f86c41b99421f5cb4aefc1d8c8e2d2f3301c888) by Klemen).

### Removed

- Removed vim comment ([f64ad78](https://github.com/NiaOrg/NiaPy/commit/f64ad78582d2d5550610a10a98ba224a3c11f32e) by zStupan).
- Removed Infinity function (duplicate of Csendes) ([94cca09](https://github.com/NiaOrg/NiaPy/commit/94cca093aa2b3e93be815b070d86aa8c38c49d6d) by zStupan).
- remove export directory (#327) ([cc77c26](https://github.com/NiaOrg/NiaPy/commit/cc77c26661e25a1c798c506183f6bfe36f7ad7c6) by zStupan).
- Remove ThrowingTask and CountingTask (#323) ([d396b0e](https://github.com/NiaOrg/NiaPy/commit/d396b0e39da97d7e9b80a3021abdb075cf92ee26) by zStupan).
- Removed algohm and benchmark utility classes. ([fedfd5f](https://github.com/NiaOrg/NiaPy/commit/fedfd5f94a029593d7ae78430e8c3bb2d757631b) by zStupan).
- removed type_parameters method, fixed examples. ([5c94493](https://github.com/NiaOrg/NiaPy/commit/5c9449325069ec9abdc667e5dc1a2c752644852a) by zStupan).
- removed statistics utility ([aaddf8d](https://github.com/NiaOrg/NiaPy/commit/aaddf8d4746805233d4b7131306e1eb8f156cfa4) by zStupan).
- removed __future__ imports ([3e67c4f](https://github.com/NiaOrg/NiaPy/commit/3e67c4f80e4ac8e3dee7a66c0100a605d21a51c9) by zStupan).
- removed duplicated tests ([3d068e3](https://github.com/NiaOrg/NiaPy/commit/3d068e33bba6a5b0ba7276e18bbc39b634e7776e) by zStupan).
- Removed scipy dependency ([333928a](https://github.com/NiaOrg/NiaPy/commit/333928abfbe522ef2f9dcbd279763bac89ebd95c) by zStupan).
- Removed unnecessary index reset in runIteration ([e5454c4](https://github.com/NiaOrg/NiaPy/commit/e5454c41dc3b01e6e610b8d94b42bbe16d6351ce) by zStupan).
- Remove PyLint and cleanup ([4fe4945](https://github.com/NiaOrg/NiaPy/commit/4fe4945debd4aea37419fe5b5413804569844381) by Grega Vrbančič).
- Remove pylint dependency from Pipfile ([107844b](https://github.com/NiaOrg/NiaPy/commit/107844b44ae6a16bbf63ed964f675059c392e5f2) by Grega Vrbančič).
- remove python 3.8 target, due to incompatibility issues with scipy and numpy libraries. ([4e5adca](https://github.com/NiaOrg/NiaPy/commit/4e5adca1b17da223968348ee3ddfc3689fe9f97a) by Grega Vrbančič).
- remove class which is not algorithm from list. ([bf6d5cd](https://github.com/NiaOrg/NiaPy/commit/bf6d5cdd5a2c204382194440a53fe1d9cd4b0e22) by Grega Vrbančič).
- Removed old files ([8c7636e](https://github.com/NiaOrg/NiaPy/commit/8c7636ea598a70c49bd17f9e434b30852b93b311) by KlemenLapTop).
- Remove unused algorithms from main files ([f9f576d](https://github.com/NiaOrg/NiaPy/commit/f9f576ddcd70d8c00e108ce7144dbd7121edb04a) by KlemenLapTop).
- Removed some bolted code ([f9968a7](https://github.com/NiaOrg/NiaPy/commit/f9968a7177a4b51a6d71c4e8a1a9cae33e4eb196) by KlemenLapTop).
- remove 3.7 env because of unsupported some dev dependencies ([061de34](https://github.com/NiaOrg/NiaPy/commit/061de340f6ce0ede0a5c62a701f928aadba632c5) by Grega Vrbančič).
- Removed newer verison of Python ([8a83382](https://github.com/NiaOrg/NiaPy/commit/8a83382be9a17b75c66e5f4f20b3699cd20fd596) by Klemen).
- Removed build files for cec competions ([f3f82df](https://github.com/NiaOrg/NiaPy/commit/f3f82df4e4f8def79a5c2ceb48ec0869aa7efb62) by Klemen).

## [1.0.1](https://github.com/NiaOrg/NiaPy/releases/tag/1.0.1) - 2018-03-21

<small>[Compare with 1.0.0](https://github.com/NiaOrg/NiaPy/compare/1.0.0...1.0.1)</small>

### Added

- add dependencies list to README with link to development dependencies list. ([35046d3](https://github.com/NiaOrg/NiaPy/commit/35046d37cff92e213c08e6bc678a0eb2e5246792) by GregaVrbancic).

### Fixed

- fix ([20148a9](https://github.com/NiaOrg/NiaPy/commit/20148a97f43ddbf3958af59d0d35547e749cf51e) by lucijabrezocnik).
- fix paper title ([3fdd630](https://github.com/NiaOrg/NiaPy/commit/3fdd630d6d3a41936a4f0ff3a68f53d6619d5b2c) by GregaVrbancic).
- fix paper styling ([8e8df85](https://github.com/NiaOrg/NiaPy/commit/8e8df85c42955fe2ed467fc302ee6c864c73fc25) by GregaVrbancic).

## [1.0.0](https://github.com/NiaOrg/NiaPy/releases/tag/1.0.0) - 2018-02-28

<small>[Compare with first commit](https://github.com/NiaOrg/NiaPy/compare/cd5a1ff3e1c9f426fde8b40a625abc654c5434c2...1.0.0)</small>

### Added

- add scripts for running all examples ([8de916b](https://github.com/NiaOrg/NiaPy/commit/8de916bfaa2591945233b48d05886eca0938fb06) by GregaVrbancic).
- add getting started guide ([df35aed](https://github.com/NiaOrg/NiaPy/commit/df35aed68a9d811f813749acee810fb2b60cd87b) by Grega Vrbančič).
- added test for PSO ([5a38f5e](https://github.com/NiaOrg/NiaPy/commit/5a38f5e490783581193ddc62d087811c4fe800b1) by firefly-cpp).
- add testing section to documentation ([c7e87bb](https://github.com/NiaOrg/NiaPy/commit/c7e87bba5b7fd8bd0765a02e1f403f870b55b74f) by GregaVrbancic).
- add documentation for support ([7d3542d](https://github.com/NiaOrg/NiaPy/commit/7d3542d7596a154ecc027046ab29c98384599756) by GregaVrbancic).
- add NiaPy logo to index ([20d09c3](https://github.com/NiaOrg/NiaPy/commit/20d09c3b0e299966b6710a9119621c5f1e752e32) by GregaVrbancic).
- adding documentation ([ae0285a](https://github.com/NiaOrg/NiaPy/commit/ae0285aba97c692fdf571bd722d678e95d888a1a) by GregaVrbancic).
- add full sphinx documentation structure. ([4a3495a](https://github.com/NiaOrg/NiaPy/commit/4a3495a791657a739170e3c965b8e31ff4e0ba7f) by GregaVrbancic).
- add basic class documentation for algorithms ([3878ff1](https://github.com/NiaOrg/NiaPy/commit/3878ff1db474b534df3b122f9c7eea497a98ca02) by GregaVrbancic).
- add .readthedocs.yml ([3351859](https://github.com/NiaOrg/NiaPy/commit/3351859e34b387a1abaa9fccf40df2790a7a0cc6) by GregaVrbancic).
- add basic documentation structure ([91ea6c9](https://github.com/NiaOrg/NiaPy/commit/91ea6c9ee5e920281caeefbbb14916ab85d22b10) by GregaVrbancic).
- add basic documentation using Sphinx ([a553637](https://github.com/NiaOrg/NiaPy/commit/a553637fde03e0611f2d8715c28205ac241bd9f6) by GregaVrbancic).
- add MinGW guide ([a25c743](https://github.com/NiaOrg/NiaPy/commit/a25c74329b20878f971ea2f7a3f85461a144f1a0) by GregaVrbancic).
- add os compatibillity fixes. ([600abd6](https://github.com/NiaOrg/NiaPy/commit/600abd6923629d09afe5cd6abf059ba593206e9e) by GregaVrbancic).
- add some mingw installation guide text ([14f24ac](https://github.com/NiaOrg/NiaPy/commit/14f24ac606316593331d9efc5a6b15aa95c3ec14) by GregaVrbancic).
- add beginning of begginers guide. ([b9bb231](https://github.com/NiaOrg/NiaPy/commit/b9bb23186edcaab2244c911fbd3ff5bbaf541219) by Grega Vrbančič).
- Add ABC example to README.md ([44f58f0](https://github.com/NiaOrg/NiaPy/commit/44f58f047cfc252359f4813b74f7d53de0211602) by Grega Vrbančič).
- add basic latex export ([3ed416a](https://github.com/NiaOrg/NiaPy/commit/3ed416a695636a64b51dfa75638219415f835dc6) by GregaVrbancic).
- add comment of arguments for fpa.py ([cb973fb](https://github.com/NiaOrg/NiaPy/commit/cb973fb908dd42981b1715ada3014430d424a132) by rhododendrom).
- add tabulate dependency. ([d34352e](https://github.com/NiaOrg/NiaPy/commit/d34352eab56f4ad1a1bb69d2637673153d668dc7) by GregaVrbancic).
- add runner export to xlsx ([ad347e9](https://github.com/NiaOrg/NiaPy/commit/ad347e9443746845bbf12c0c53d63eea4228b50e) by GregaVrbancic).
- add runner fixes. add runner export to json ([43a8f00](https://github.com/NiaOrg/NiaPy/commit/43a8f0082c20439077cf4413a334156f017177b1) by GregaVrbancic).
- add abc to runner ([b1157c1](https://github.com/NiaOrg/NiaPy/commit/b1157c1943a1ed6077a04d8c8a32bce1bdfc9f55) by GregaVrbancic).
- add entries in README.md ([1ad4bd0](https://github.com/NiaOrg/NiaPy/commit/1ad4bd013d16659a157fa31c61931ec92012be3b) by GregaVrbancic).
- add schwefel variation implementations. ([2e9ff89](https://github.com/NiaOrg/NiaPy/commit/2e9ff89b1af22af2bf72eb492385878a7b2e357f) by GregaVrbancic).
- add whitley function implementation ([8d05b28](https://github.com/NiaOrg/NiaPy/commit/8d05b28a69029f7c377dbd5e42e6edbca30cdf3f) by GregaVrbancic).
- add contributors list to README.md ([7b2c59a](https://github.com/NiaOrg/NiaPy/commit/7b2c59a373c5b67539bfdc36cc58ae686c259b1f) by Grega Vrbančič).
- Added jDE,PSO,ABC,GA(buggy code) ([0f1e3a6](https://github.com/NiaOrg/NiaPy/commit/0f1e3a690153c12d696b3a35e7db4a15c067981d) by Uroš Mlakar).
- add support for all algorithms in Runner. add example usage with test. ([95ce127](https://github.com/NiaOrg/NiaPy/commit/95ce127f5ec54a7c9570f4cc146cf5be4a01b5af) by GregaVrbancic).
- add support for custom benchmark in runner. ([8f058c6](https://github.com/NiaOrg/NiaPy/commit/8f058c6020c07fa68bbfe170d2583913713f9d23) by GregaVrbancic).
- add support for DE algorithm ([791eb24](https://github.com/NiaOrg/NiaPy/commit/791eb24699c5d6198be2cb5b5f1ff32a5f739ea4) by Grega Vrbančič).
- add basic structure for runner ([20e4f29](https://github.com/NiaOrg/NiaPy/commit/20e4f291aed300984ed92cb73f93a30a4a422fb8) by GregaVrbancic).
- add modified algorithm implementation  (#17) ([b39ade5](https://github.com/NiaOrg/NiaPy/commit/b39ade59922e77897ae703afed09f1248dd3aba8) by Grega Vrbančič).
- add fpa example. update README.md with example. ([f9c33ec](https://github.com/NiaOrg/NiaPy/commit/f9c33ec320a4acac1f8991d123fd97a438b95995) by GregaVrbancic).
- add benchmarks module ([9d22ae6](https://github.com/NiaOrg/NiaPy/commit/9d22ae63c566893585aea6e3f0a64116ef1ffada) by GregaVrbancic). 	modified: NiaPy/__init__.py, 	new file: NiaPy/benchmarks/__init__.py, 	modified: NiaPy/benchmarks/rastrigin.py, 	modified: NiaPy/benchmarks/rosenbrock.py, 	modified: NiaPy/benchmarks/sphere.py
- add missing test file ([9a9c510](https://github.com/NiaOrg/NiaPy/commit/9a9c510295d459ee7e5dd0bfe4f757d4f4ace282) by GregaVrbancic).
- add simple test ([d241db1](https://github.com/NiaOrg/NiaPy/commit/d241db16e7848186387a86755b30da1b855ee6a8) by GregaVrbancic).
- add PR and issue templates. add some documentation ([f528731](https://github.com/NiaOrg/NiaPy/commit/f528731fa3a227485df1dddce0c4710d42ad8ca3) by Grega Vrbančič).
- added reference for DE ([dfab1a6](https://github.com/NiaOrg/NiaPy/commit/dfab1a634ab8b9ecc9ab3e26c802bdd34d6b2c50) by firefly-cpp).
- add needed dependencies (#7) ([8c5564c](https://github.com/NiaOrg/NiaPy/commit/8c5564c11c9affd9e8f025cb3b4f909a1c839331) by Grega Vrbančič).
- adding flower pollination algorithm ([0fec37f](https://github.com/NiaOrg/NiaPy/commit/0fec37f9483f0bf0a4fab625356ad3a41028c685) by rhododendrom).
- add hybrid bat algorithm implementation with example ([2c86e04](https://github.com/NiaOrg/NiaPy/commit/2c86e043717e01bac591d435b8cf6f02fd40ecb9) by GregaVrbancic).
- add content to README.md ([6c153a8](https://github.com/NiaOrg/NiaPy/commit/6c153a849b16a1063dd8385b35f036467757f888) by GregaVrbancic).
- add 2.7.14 python environment to .travis.yml ([abbcb45](https://github.com/NiaOrg/NiaPy/commit/abbcb45474024700e7a90d33ebc35d07e5be7f94) by GregaVrbancic).
- add featuring algorithms in README.md ([56b3891](https://github.com/NiaOrg/NiaPy/commit/56b3891821b33f241bc88b2d599afa7be92336fa) by GregaVrbancic).
- add disclaimer to README.md ([893a1b9](https://github.com/NiaOrg/NiaPy/commit/893a1b93348586cd9719d3152856205e2e8f9c0d) by GregaVrbancic).

### Fixed

- fix algorithms docs ([d885664](https://github.com/NiaOrg/NiaPy/commit/d885664e3ac1a31cf63263a7b16962a1d17c9aab) by GregaVrbancic).
- fix README.rst ([667b018](https://github.com/NiaOrg/NiaPy/commit/667b018199683058136f6f4e67e4932ac7413f46) by GregaVrbancic).
- fix cs code style ([a145abf](https://github.com/NiaOrg/NiaPy/commit/a145abfd82d9548aedaf0b71c1d594b16d2b0e79) by Grega Vrbančič).
- fixes PyPI project description style ([1fb9b90](https://github.com/NiaOrg/NiaPy/commit/1fb9b9033dccc0bb72e7672455c0c2da6545119b) by GregaVrbancic).
- fixes image issue in PyPI project description ([bf90995](https://github.com/NiaOrg/NiaPy/commit/bf90995232af990e920a2ba2009594a4fc5da787) by GregaVrbancic).
- fixes build scripts. version bump. ([8dda8e5](https://github.com/NiaOrg/NiaPy/commit/8dda8e5cc8c9a44bb0ec7ea51028d3f1a9008a7b) by GregaVrbancic).
- fixes PyPI project description. version bump. ([f0c7b5c](https://github.com/NiaOrg/NiaPy/commit/f0c7b5c1bac6743e5e03c676286980af931bd3af) by GregaVrbancic).
- fix ([8bdee89](https://github.com/NiaOrg/NiaPy/commit/8bdee890fcd529c64c33839c1836db94d0eb3803) by Lucija Brezočnik).
- fix code for python versions compatibillity ([94d605f](https://github.com/NiaOrg/NiaPy/commit/94d605fe14da9cd9b471ca5bb86d78aec5e8ed6c) by GregaVrbancic).
- fix call method ([219d691](https://github.com/NiaOrg/NiaPy/commit/219d691d337c1dadc7cd4daea0a8e1bbf45b2fb3) by GregaVrbancic).
- fix code style issues ([44eeb0b](https://github.com/NiaOrg/NiaPy/commit/44eeb0b3f6113e876da0e5d67f623a6dd0c8b6a0) by GregaVrbancic).
- fix build ([f8dab84](https://github.com/NiaOrg/NiaPy/commit/f8dab84a9a84c6bb5a9315ca07c3052edee53309) by Lucija Brezočnik).
- fix docs ([e9c4c60](https://github.com/NiaOrg/NiaPy/commit/e9c4c608bb4fc7bea49524da84004a5d16d7a929) by Grega Vrbančič).
- fixes on jDE ([ef5dfcf](https://github.com/NiaOrg/NiaPy/commit/ef5dfcf6607b61602cf6ca2a25b61c4a3fdd1342) by firefly-cpp).
- fixes ([f4b2673](https://github.com/NiaOrg/NiaPy/commit/f4b2673a60f2076ebb012fefc02c480fb98a3c4f) by Grega Vrbančič).
- fix code style ([06d7c71](https://github.com/NiaOrg/NiaPy/commit/06d7c7189b6e952dd4fe37cc8e3d785ced2013c0) by Grega Vrbančič).
- Fixed some problems in CS ([062855b](https://github.com/NiaOrg/NiaPy/commit/062855ba0473cfb9e08f1d587ad8f4edec04c2c9) by rhododendrom).
- fix auto build docs ([ecf9a4e](https://github.com/NiaOrg/NiaPy/commit/ecf9a4e347ddad8d7f306c84d6b400db4b22a397) by GregaVrbancic).
- fix docs build ([97359ea](https://github.com/NiaOrg/NiaPy/commit/97359ea27e18938f6358563d26acf0db55ad52ec) by GregaVrbancic).
- fix indent ([b56c412](https://github.com/NiaOrg/NiaPy/commit/b56c412700b9e741a02ff3fa62a68edde3eae9be) by lucijabrezocnik).
- fix codestyle ([b3bc7ab](https://github.com/NiaOrg/NiaPy/commit/b3bc7abee38f744daaccce48d007c3f610081de0) by Grega Vrbančič).
- fixing codestyle ([6f7de3b](https://github.com/NiaOrg/NiaPy/commit/6f7de3b203607fa2ae4bccea50fa80c066c925dc) by Grega Vrbančič).
- Fixed evals, added cuckoo search ([372ddbe](https://github.com/NiaOrg/NiaPy/commit/372ddbe8998b3fc18439688ae860308410ee92e2) by Uroš Mlakar).
- fix issues ([dbf2c1f](https://github.com/NiaOrg/NiaPy/commit/dbf2c1f9b76aa6193cdabe4dac93ba191218d5b1) by Lucija Brezočnik).
- fix setup.py ([a86d191](https://github.com/NiaOrg/NiaPy/commit/a86d191198cb9cf3dbc78218278ae0e1e64f3339) by GregaVrbancic).
- fix division by 0 ([0e9e112](https://github.com/NiaOrg/NiaPy/commit/0e9e1124a72e36f0b6aaf5114da137e9e619eba6) by GregaVrbancic).
- fix latex export ([6f8895d](https://github.com/NiaOrg/NiaPy/commit/6f8895ddc3a5ba8c53a51ba2c83080fe1f6f9af6) by GregaVrbancic).
- fix code style of function tests ([d37a920](https://github.com/NiaOrg/NiaPy/commit/d37a920283b8310dcfc32550941d76718cf25192) by GregaVrbancic).
- fixed ([d27d2c8](https://github.com/NiaOrg/NiaPy/commit/d27d2c8aafd9b42bcc76b00cbde850de2d318ab9) by lucijabrezocnik).
- fix code style syntax ([613bd03](https://github.com/NiaOrg/NiaPy/commit/613bd03ac1275f09cb4f9e1888929f5296a20a45) by Grega Vrbančič).
- fix merge ([1253298](https://github.com/NiaOrg/NiaPy/commit/1253298405498701c0468dac60e2cd06542a9a2a) by GregaVrbancic).
- fix code style and comment ([116ff3a](https://github.com/NiaOrg/NiaPy/commit/116ff3a7c8e0bba50e1bb12b01681208e79b0247) by GregaVrbancic).
- fix bounds for sphere function ([d669d11](https://github.com/NiaOrg/NiaPy/commit/d669d11ab9904b576251e5a9a2a47c0bc8e10b93) by GregaVrbancic).
- fix issues with benchmarks. ([58badd2](https://github.com/NiaOrg/NiaPy/commit/58badd2ad4c5565751339a9118aba04a1826ee0e) by GregaVrbancic).
- fix logger ([f6ac839](https://github.com/NiaOrg/NiaPy/commit/f6ac839ffdd6fc2ff31148d0dcbf28916f335c64) by GregaVrbancic).
- fix old class notation ([a1bc347](https://github.com/NiaOrg/NiaPy/commit/a1bc347752dae41222da5dff3c9958348bc39354) by GregaVrbancic).
- fix test code style ([4a4df88](https://github.com/NiaOrg/NiaPy/commit/4a4df88bbea889b066e02a6704d46e64945d7886) by GregaVrbancic).
- fixing indentation ([c80aa38](https://github.com/NiaOrg/NiaPy/commit/c80aa38fd3aa8bd4988867c3af8c0d84a170cae5) by firefly-cpp).

### Changed

- changes ([951a224](https://github.com/NiaOrg/NiaPy/commit/951a224aad100fbfb1c3b9f44a7c7b7348ab7df6) by firefly-cpp).
- changes in PSO ([e3f0066](https://github.com/NiaOrg/NiaPy/commit/e3f00661facb32f0c08fd17ea5e450dea62d80c9) by firefly-cpp).
- changes in DE & jDE ([b579a8a](https://github.com/NiaOrg/NiaPy/commit/b579a8ab418001d5360d086cf0e5d99dc9eef745) by rhododendrom).
- changes in CS ([30cd1af](https://github.com/NiaOrg/NiaPy/commit/30cd1aff1ee688c3f217abb232f8bc428dd158d1) by rhododendrom).
- changes in README ([df761d8](https://github.com/NiaOrg/NiaPy/commit/df761d8d57392357f58b3fa1ca84278de12a1a13) by firefly-cpp).
- changes in FA, HBA ([f6685cf](https://github.com/NiaOrg/NiaPy/commit/f6685cfd903c94d5ca7fe5314a45c66d74c6b84c) by firefly-cpp).
- changed FPA ([6c9f445](https://github.com/NiaOrg/NiaPy/commit/6c9f4458bb2b69270aca552a887c6b46e351a863) by firefly-cpp).
- changed gwo ([246d84e](https://github.com/NiaOrg/NiaPy/commit/246d84e01b268c6188cbcb36d38ce23918efd8f5) by firefly-cpp).

### Removed

- remove print ([ab9582f](https://github.com/NiaOrg/NiaPy/commit/ab9582fcab234d9e0e173ce1ea229880d1fdb618) by firefly-cpp).
- remove tabulate dependency ([9ed388b](https://github.com/NiaOrg/NiaPy/commit/9ed388b82ff17da0646997c5983fa2cbe3864fd0) by GregaVrbancic).

## [2.5.2](https://github.com/NiaOrg/NiaPy/releases/tag/2.5.2) - 2025-01-06

<small>[Compare with v2.5.1](https://github.com/NiaOrg/NiaPy/compare/v2.5.1...2.5.2)</small>

### Fixed

- Fix ([54ef8df](https://github.com/NiaOrg/NiaPy/commit/54ef8df9166e8df9518ec4f0a3faca09a7d4ee86) by Grega Vrbančič).
- fix dependabot config ([109563f](https://github.com/NiaOrg/NiaPy/commit/109563f3b51ba16ff809ae9cffc2f7f2e8c1ded3) by Grega Vrbančič).
- Fix numpy 2.0 compatibility in ILSHADE implementation ([99cb246](https://github.com/NiaOrg/NiaPy/commit/99cb246ed483d5961d4ff17395732abcb85dced1) by Iztok Fister Jr.).

## [v2.5.1](https://github.com/NiaOrg/NiaPy/releases/tag/v2.5.1) - 2024-10-29

<small>[Compare with v2.3.1](https://github.com/NiaOrg/NiaPy/compare/v2.3.1...v2.5.1)</small>

### Added

- added run and test files ([362f5a9](https://github.com/NiaOrg/NiaPy/commit/362f5a933a149f76c1f9c421c44938f97c162e54) by Grega).

### Fixed

- fix: scout bee phrase of ABC ([81a4fd9](https://github.com/NiaOrg/NiaPy/commit/81a4fd92ea3834a0224835639aaf706eeb2340e0) by 陈薛强).
- fixed comma __init__.py ([2c6e4f2](https://github.com/NiaOrg/NiaPy/commit/2c6e4f29ef686102fedea8e4cc5e7039b2d0ced6) by GregaRubin).
- fixed numpy compatibility errors ([6ba82fa](https://github.com/NiaOrg/NiaPy/commit/6ba82fa28fb68644b2cee16976fd69d834709001) by zStupan).

## [v2.3.1](https://github.com/NiaOrg/NiaPy/releases/tag/v2.3.1) - 2024-05-17

<small>[Compare with v2.3.0](https://github.com/NiaOrg/NiaPy/compare/v2.3.0...v2.3.1)</small>

### Fixed

- fix: workflow for publishing to pypi ([9e61439](https://github.com/NiaOrg/NiaPy/commit/9e61439fb080b72deec22e8e96c7bd20772b981a) by Grega Vrbančič).

## [v2.3.0](https://github.com/NiaOrg/NiaPy/releases/tag/v2.3.0) - 2024-05-17

<small>[Compare with v2.2.0](https://github.com/NiaOrg/NiaPy/compare/v2.2.0...v2.3.0)</small>

## [v2.2.0](https://github.com/NiaOrg/NiaPy/releases/tag/v2.2.0) - 2024-05-17

<small>[Compare with 2.1.0](https://github.com/NiaOrg/NiaPy/compare/2.1.0...v2.2.0)</small>

### Added

- add example code ([de3a522](https://github.com/NiaOrg/NiaPy/commit/de3a5229dfd366634ab0321e6421ba9817519450) by zStupan).

### Removed

- Remove TestingTask class ([d783f69](https://github.com/NiaOrg/NiaPy/commit/d783f69f6049c9baa6dc79189c47e1ac16d96a75) by zStupan).

## [2.1.0](https://github.com/NiaOrg/NiaPy/releases/tag/2.1.0) - 2023-12-19

<small>[Compare with 2.0.5](https://github.com/NiaOrg/NiaPy/compare/2.0.5...2.1.0)</small>

### Added

- Add repology badge ([6d56ff5](https://github.com/NiaOrg/NiaPy/commit/6d56ff579d42c5a4960f7ff5e7d482628bdb3967) by Iztok Fister Jr).
- Added pyproject.toml and poetry lock ([f459f56](https://github.com/NiaOrg/NiaPy/commit/f459f56152fa8da1e027d125233f44931706bff0) by zStupan).
- added before_run and after_run callbacks. added a reference to the algorithm in Callback class ([f54f7c2](https://github.com/NiaOrg/NiaPy/commit/f54f7c2008a20eee90ce1447406bfd7e3fa9dcab) by zStupan).
- added callback example ([ea82514](https://github.com/NiaOrg/NiaPy/commit/ea82514dff8aa252652c7f7dd7ad059d91721c92) by zStupan).
- Added callbacks, removed the run_task and iteration_generator methods, moved functionallity to Algorithm.run ([cc08dac](https://github.com/NiaOrg/NiaPy/commit/cc08dac1163f96bb6ee2ed394a333ebe730b2582) by zStupan).

### Fixed

- fixed tests ([a9e68b4](https://github.com/NiaOrg/NiaPy/commit/a9e68b4f9f3926aaa5ee586c0fc69a0fc597bf90) by zStupan).
- fix pypi workflow ([5966cf3](https://github.com/NiaOrg/NiaPy/commit/5966cf330a89ec282008d0395cab47e4261b7e89) by zStupan).
- fix docs warnings ([ab71ddc](https://github.com/NiaOrg/NiaPy/commit/ab71ddcd5b840fdc4032eeec44d37f9be8be91c0) by zStupan).

### Removed

- removed unused files ([a48d1ff](https://github.com/NiaOrg/NiaPy/commit/a48d1ffd342aea27dbb1f81780acca7ed8fddce5) by zStupan).
- remove pytest-custom-exit-code plugin ([90a15ed](https://github.com/NiaOrg/NiaPy/commit/90a15ed1b9cb85c399616370d9f76f182ef59f43) by zStupan).

## [2.0.5](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.5) - 2023-03-26

<small>[Compare with 2.0.4](https://github.com/NiaOrg/NiaPy/compare/2.0.4...2.0.5)</small>

### Fixed

- fixed exporting to excel ([45d0e5f](https://github.com/NiaOrg/NiaPy/commit/45d0e5ff3f0d327b21d35704af49b76370bc5da2) by zStupan).

## [2.0.4](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.4) - 2022-11-20

<small>[Compare with 2.0.3](https://github.com/NiaOrg/NiaPy/compare/2.0.3...2.0.4)</small>

### Fixed

- Fix lint errors ([51d46b2](https://github.com/NiaOrg/NiaPy/commit/51d46b22dbda926b8d69e8dbfedd8f3099db1d44) by zStupan).

## [2.0.3](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.3) - 2022-09-03

<small>[Compare with 2.0.2](https://github.com/NiaOrg/NiaPy/compare/2.0.2...2.0.3)</small>

### Fixed

- Fix issue with verions ([8c2db3e](https://github.com/NiaOrg/NiaPy/commit/8c2db3edac1b853facc90f1eaffc41e21b45a64d) by Grega Vrbančič).
- fixes in lshade.py ([25704ba](https://github.com/NiaOrg/NiaPy/commit/25704bae949238ef41ad93513c830554b45381bd) by Ales).
- fixes in  shade.py ([e6e5a4a](https://github.com/NiaOrg/NiaPy/commit/e6e5a4a37af903e081e7598718e4923b94886b0b) by Ales).

## [2.0.2](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.2) - 2022-05-22

<small>[Compare with 2.0.1](https://github.com/NiaOrg/NiaPy/compare/2.0.1...2.0.2)</small>

### Added

- Added get_parameters to ParticleSwarmOptimization ([9a392f6](https://github.com/NiaOrg/NiaPy/commit/9a392f60431ffa8069bc981257e1178627fbf315) by zStupan).

### Fixed

- Fix get_parameters ([c8acca8](https://github.com/NiaOrg/NiaPy/commit/c8acca835654449c08240416bb04cc075f883a28) by zStupan).

## [2.0.1](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.1) - 2022-03-05

<small>[Compare with 2.0.0](https://github.com/NiaOrg/NiaPy/compare/2.0.0...2.0.1)</small>

### Added

- Add instructions for install from AUR ([e437349](https://github.com/NiaOrg/NiaPy/commit/e43734905f8c60356b5e824f9f2ae0eec15a73c6) by Carlos Aznarán Laos).
- Add nice badge for showing the total downloads of this package (#370) ([08f24ff](https://github.com/NiaOrg/NiaPy/commit/08f24ffc79fe324bc9c66ee7186ef98633026005) by firefly-cpp). Co-authored-by: Grega Vrbančič <grega.vrbancic@gmail.com>
- Add incremental testing to main workflow supported with cache (#369) ([652f482](https://github.com/NiaOrg/NiaPy/commit/652f482c1212d60ffa156eeadd712a5a7b20b9c9) by Grega Vrbančič).
- Add pytest-testmon to reduce the execution time of tests. (#366) ([906db6c](https://github.com/NiaOrg/NiaPy/commit/906db6cbd082ebb3b4ac8f96e969914fba1860da) by Grega Vrbančič).

### Fixed

- fix formatting ([5b2c174](https://github.com/NiaOrg/NiaPy/commit/5b2c174c5d8c085191be1cea4dbbac1547cc4f90) by zStupan).
- Fix example ([9f0d807](https://github.com/NiaOrg/NiaPy/commit/9f0d8070946d3799cb94343b7d7821536ba27aea) by zStupan).
- fix broken flake8 ([6433e0e](https://github.com/NiaOrg/NiaPy/commit/6433e0e00857c530cdccc1d3e6c99e5b4b47a360) by zStupan).
- Fix setup error ([6f26a93](https://github.com/NiaOrg/NiaPy/commit/6f26a93703162726a949db5e2997e7c5a2ad0b59) by zStupan).
- Fix bash configuration in main workflow ([4f9108c](https://github.com/NiaOrg/NiaPy/commit/4f9108cebca729a8dd6d60c9569be29ea0846b14) by Grega Vrbančič).
- fixed linter error ([fe545db](https://github.com/NiaOrg/NiaPy/commit/fe545db33a31465bdefd0f3103cca2ef5c43f645) by zStupan).
- fixed Alpine2 test ([1bc80de](https://github.com/NiaOrg/NiaPy/commit/1bc80de124d7503d81f67c46ab55f54947a818c8) by zStupan).
- Fixed clonalg implementation ([d14257c](https://github.com/NiaOrg/NiaPy/commit/d14257ccb7868c7519ae72f8886d2e1722cc95e8) by zStupan).
- Fixed michalewicz references ([4e1324e](https://github.com/NiaOrg/NiaPy/commit/4e1324ed9988aa27999f5d8a86a29cb581a01981) by Francisco J. Solis).
- Fixed more typos in Python files ([5b38deb](https://github.com/NiaOrg/NiaPy/commit/5b38debe1f81788082153af59d2ce3a7c314eae4) by Francisco J. Solis).
- Fixed typos over comments on Python files ([3698516](https://github.com/NiaOrg/NiaPy/commit/3698516f1c46fc0e64e535ef5e87fce2f17e1351) by Francisco J. Solis).

## [2.0.0](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0) - 2021-12-27

<small>[Compare with 2.0.0rc18](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc18...2.0.0)</small>

### Added

- Add badge for Fedora (#356) ([c707ed3](https://github.com/NiaOrg/NiaPy/commit/c707ed30a1f4011fd3e4d68f4e904022a8530d03) by firefly-cpp).
- Add test_loa.py ([393b495](https://github.com/NiaOrg/NiaPy/commit/393b49596aaca6ee56f179f31d82557feff45064) by AljoM).
- Added an algorithm ([8a323c0](https://github.com/NiaOrg/NiaPy/commit/8a323c0255ff302d599a8ff80833bfd15c80a985) by AljoM).
- Added run_loa.py ([8788848](https://github.com/NiaOrg/NiaPy/commit/8788848cea21e5bf0b84007fc993f812405d9a56) by AljoM).
- Added loa.py ([2d7f1d4](https://github.com/NiaOrg/NiaPy/commit/2d7f1d4d8dd15c778b3a7a2c02be3851a6c7d892) by AljoM).
- Added missing test problems. ([e7323ce](https://github.com/NiaOrg/NiaPy/commit/e7323ce952d3a67059014f4e78796016c43ed0c9) by zStupan).

### Fixed

- Fixed flake8 versions ([85f1531](https://github.com/NiaOrg/NiaPy/commit/85f1531dfc4f2816ff5d418bf85febb0b8fe2e0b) by zStupan).
- Fix error loa.py ([ef77b5e](https://github.com/NiaOrg/NiaPy/commit/ef77b5e62cb867db910dc0695a0ca0711876b791) by AljoM).
- Fixed bug ([4e9afb4](https://github.com/NiaOrg/NiaPy/commit/4e9afb4a601303482a2296d5943fb0058f8a1934) by zStupan).
- Fixed csendes function. ([8b0c2d8](https://github.com/NiaOrg/NiaPy/commit/8b0c2d8ff16b1c9243424282c60f52c43a790974) by zStupan).

### Removed

- Removed vim comment ([f64ad78](https://github.com/NiaOrg/NiaPy/commit/f64ad78582d2d5550610a10a98ba224a3c11f32e) by zStupan).
- Removed Infinity function (duplicate of Csendes) ([94cca09](https://github.com/NiaOrg/NiaPy/commit/94cca093aa2b3e93be815b070d86aa8c38c49d6d) by zStupan).

## [2.0.0rc18](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0rc18) - 2021-08-18

<small>[Compare with 2.0.0rc17](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc17...2.0.0rc18)</small>

### Added

- Added CLONALG. ([95df86c](https://github.com/NiaOrg/NiaPy/commit/95df86c51d37dbb9401cfa420bdf6800d42b34e8) by zStupan).
- Add Python 3.10 tag (#336) ([ae8e112](https://github.com/NiaOrg/NiaPy/commit/ae8e1128bfe07034d6cf6f2c930a9f6e7d2443bc) by firefly-cpp).
- added Problems.md ([bf7a5df](https://github.com/NiaOrg/NiaPy/commit/bf7a5df3f5727c4eaaa95c68bf7161953ef7a229) by zStupan).
- added feature selection tutorial ([57965bf](https://github.com/NiaOrg/NiaPy/commit/57965bfcf6143fa28b09ff73e7613a1ab079995a) by zStupan).

### Fixed

- fixed docs ([cb40a46](https://github.com/NiaOrg/NiaPy/commit/cb40a460d88c11981f6a0346c84be7170292b8c8) by zStupan).
- fixed maximization ([ba3d8aa](https://github.com/NiaOrg/NiaPy/commit/ba3d8aaf567a3e7333aa8b072748ae39d6516e20) by zStupan).

## [2.0.0rc17](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0rc17) - 2021-06-10

<small>[Compare with 2.0.0rc16](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc16...2.0.0rc17)</small>

### Added

- added missing algorithms to factory ([9306a5c](https://github.com/NiaOrg/NiaPy/commit/9306a5c456ee9006780cdae3be95b32a342b8ed8) by zStupan).
- Added flag to enable/disable swarming ([a6bdd5e](https://github.com/NiaOrg/NiaPy/commit/a6bdd5e4f3d2a7deec6042aff92dd2685f05f264) by zStupan).

### Fixed

- Fixed Maximization (#329) ([a8efe76](https://github.com/NiaOrg/NiaPy/commit/a8efe76bbab1293d2d2876262acd29290fdd97b7) by zStupan).
- Fix typo in jade.py (#324) ([616b4eb](https://github.com/NiaOrg/NiaPy/commit/616b4eb0b45b9e429088157d3ea823e19f86e888) by Ikko Ashimine). Co-authored-by: Grega Vrbančič <grega.vrbancic@gmail.com>
- Fix detection of two digit Python version ([da2924f](https://github.com/NiaOrg/NiaPy/commit/da2924f57a88dd1e13e882eae23d82f2afa024a1) by Tomas Hrnciar).

### Removed

- remove export directory (#327) ([cc77c26](https://github.com/NiaOrg/NiaPy/commit/cc77c26661e25a1c798c506183f6bfe36f7ad7c6) by zStupan).
- Remove ThrowingTask and CountingTask (#323) ([d396b0e](https://github.com/NiaOrg/NiaPy/commit/d396b0e39da97d7e9b80a3021abdb075cf92ee26) by zStupan).

## [2.0.0rc16](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0rc16) - 2021-05-26

<small>[Compare with 2.0.0rc15](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc15...2.0.0rc16)</small>

### Fixed

- Fixed import error. ([09a6e7f](https://github.com/NiaOrg/NiaPy/commit/09a6e7f9c1d55788864bf962fc08ce596d000862) by zStupan).

## [2.0.0rc15](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0rc15) - 2021-05-14

<small>[Compare with 2.0.0rc14](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc14...2.0.0rc15)</small>

### Added

- Added factory util functions. ([0a401cc](https://github.com/NiaOrg/NiaPy/commit/0a401ccb25bda64b09a398a969da66f15aaea6d5) by zStupan).

### Fixed

- fixed linter errors ([bd75cf6](https://github.com/NiaOrg/NiaPy/commit/bd75cf656d66cf34a1825bcde3d908298800dfb7) by zStupan).
- fixed docs ([10a46f6](https://github.com/NiaOrg/NiaPy/commit/10a46f64611aff49352064fc3996dcf0c7d3742c) by zStupan).

### Changed

- Changed package name to lowercase ([3bb1286](https://github.com/NiaOrg/NiaPy/commit/3bb12864f5e68b4a7d202ce58ca9e228216e7a90) by zStupan).

### Removed

- Removed algohm and benchmark utility classes. ([fedfd5f](https://github.com/NiaOrg/NiaPy/commit/fedfd5f94a029593d7ae78430e8c3bb2d757631b) by zStupan).
- removed type_parameters method, fixed examples. ([5c94493](https://github.com/NiaOrg/NiaPy/commit/5c9449325069ec9abdc667e5dc1a2c752644852a) by zStupan).
- removed statistics utility ([aaddf8d](https://github.com/NiaOrg/NiaPy/commit/aaddf8d4746805233d4b7131306e1eb8f156cfa4) by zStupan).
- removed __future__ imports ([3e67c4f](https://github.com/NiaOrg/NiaPy/commit/3e67c4f80e4ac8e3dee7a66c0100a605d21a51c9) by zStupan).
- removed duplicated tests ([3d068e3](https://github.com/NiaOrg/NiaPy/commit/3d068e33bba6a5b0ba7276e18bbc39b634e7776e) by zStupan).

## [2.0.0rc14](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0rc14) - 2021-04-23

<small>[Compare with 2.0.0rc13](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc13...2.0.0rc14)</small>

### Added

- added a more robust backwards compatible check for main thread ([4bcd79f](https://github.com/NiaOrg/NiaPy/commit/4bcd79f14edfe1eb4adc9bd3f7ed5b89554e62bf) by zStupan).

### Fixed

- fixed imports ([ff1317a](https://github.com/NiaOrg/NiaPy/commit/ff1317a832a3da34ab9cc9e89e7d9f217295f745) by zStupan).
- fixed error in _is_main_process_or_thread ([9f086db](https://github.com/NiaOrg/NiaPy/commit/9f086db4b37d6776b7496a0857da20412e9aed2b) by zStupan).
- fixed linting error ([716bace](https://github.com/NiaOrg/NiaPy/commit/716baceb6b88222d02f1a853a076d4671955f3cd) by zStupan).
- fixed run method ([1613f5e](https://github.com/NiaOrg/NiaPy/commit/1613f5ea883ef952907def626814f98dd30236b0) by zStupan).
- Fix flake8 Linting ([75f4029](https://github.com/NiaOrg/NiaPy/commit/75f40298b8506a276ed96918f8e4502ffb67392d) by Francisco J. Solis).
- Fixed ASO warnings ([7dc6d55](https://github.com/NiaOrg/NiaPy/commit/7dc6d55d0674c100a4aa0bc054264e65410dc1bd) by Francisco J. Solis).
- Fixed JADE algorithm ([c31a243](https://github.com/NiaOrg/NiaPy/commit/c31a243a5aa1e6b570ca49827e0d3b9733caa87e) by Francisco J. Solis).
- Fixed FA warnings ([e5c753f](https://github.com/NiaOrg/NiaPy/commit/e5c753fc496e5cd9da0f8023cf393e69a0349881) by Francisco J. Solis).
- Fixed ES warnings ([00aa68b](https://github.com/NiaOrg/NiaPy/commit/00aa68b7e251448c7c8bbe174fcf9ea3c047d020) by Francisco J. Solis).
- Fixed bug in Algorithm.runYield (#295) ([fed55ba](https://github.com/NiaOrg/NiaPy/commit/fed55bacb48e94351cdc7feca168e986beb575e9) by zStupan).

### Removed

- Removed scipy dependency ([333928a](https://github.com/NiaOrg/NiaPy/commit/333928abfbe522ef2f9dcbd279763bac89ebd95c) by zStupan).

## [2.0.0rc13](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0rc13) - 2021-03-10

<small>[Compare with 2.0.0rc12](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc12...2.0.0rc13)</small>

### Added

- Added BFOA example ([fed0b20](https://github.com/NiaOrg/NiaPy/commit/fed0b204a2244af86732ec18e56257ce40aea095) by zStupan).
- Added BFOA implementation ([0b5b6a8](https://github.com/NiaOrg/NiaPy/commit/0b5b6a8c18b711284d47668f5c5311213811eb02) by zStupan).

### Fixed

- Fixed BFOA implementation ([1bd84b9](https://github.com/NiaOrg/NiaPy/commit/1bd84b9517fb0993a030bd654a531936c06da752) by zStupan).
- Fixed spelling mistake in BFOA test ([194117d](https://github.com/NiaOrg/NiaPy/commit/194117dc3d9c61bcdd0dcac262a430ff2cc4eaf0) by zStupan).
- Fixed bug in AlgorithmTestCase.test_algorithm_run method where test would fail if nGEN or nFES were provided as arguments ([cffd57e](https://github.com/NiaOrg/NiaPy/commit/cffd57e8f331ffeb7b00c3cc63493f9aca0c7706) by zStupan).
- fix dependecy problems ([29440ba](https://github.com/NiaOrg/NiaPy/commit/29440baf26655d002a3b8877d3c6d7b0b9376c0a) by Grega Vrbančič).

### Removed

- Removed unnecessary index reset in runIteration ([e5454c4](https://github.com/NiaOrg/NiaPy/commit/e5454c41dc3b01e6e610b8d94b42bbe16d6351ce) by zStupan).

## [2.0.0rc12](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0rc12) - 2020-12-04

<small>[Compare with 2.0.0rc11](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc11...2.0.0rc12)</small>

### Added

- Added mean skipping NaNs and infs ([ca02a4d](https://github.com/NiaOrg/NiaPy/commit/ca02a4dd70ae99d027695ba1069c133a95297c0b) by Francisco J. Solis-Munoz).

### Fixed

- Fixed some LaTeX formulas (#279) ([d362d8c](https://github.com/NiaOrg/NiaPy/commit/d362d8cb051fc69b9a199cfba7f754c370c1006a) by sisco0).
- Fixed some latex related errors ([e929187](https://github.com/NiaOrg/NiaPy/commit/e92918779221b1f61728178d04b3f85a87d2687e) by Francisco J. Solis-Munoz).
- Fixing issues related to tests at infinity benchmark and NPAging DE. (#267) ([cea3b5f](https://github.com/NiaOrg/NiaPy/commit/cea3b5f1917a60cc39b4ac5552e58524a53dbe97) by sisco0).
- Fixing proportional function for ANpDETestCase ([365c24e](https://github.com/NiaOrg/NiaPy/commit/365c24e47bc52260c42f0e0b619f29b13a443996) by Francisco J. Solis-Munoz).
- Fix setup.py io ([b53a41f](https://github.com/NiaOrg/NiaPy/commit/b53a41f168b35a867a2569f7ad3e9856e1922c62) by Grega Vrbančič).
- Fix encoding issue ([cc4ce62](https://github.com/NiaOrg/NiaPy/commit/cc4ce627ca5881560569b2108c609560dbe62878) by Grega Vrbančič).
- Fix build_description, update README.rst ([d9be406](https://github.com/NiaOrg/NiaPy/commit/d9be406dd0e35016d9dbc475b5ba7bf4190122c9) by Grega Vrbančič).

## [2.0.0rc11](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0rc11) - 2020-07-19

<small>[Compare with 2.0.0rc10](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc10...2.0.0rc11)</small>

### Added

- Add workflow for publish to anaconda, setup.py fixes (#259) ([16532a5](https://github.com/NiaOrg/NiaPy/commit/16532a5ef66356b043ac8731e5d666e8aaf43f76) by Grega Vrbančič).
- Add python 3.8 (#250) ([1526826](https://github.com/NiaOrg/NiaPy/commit/15268263e2709a71df970c9529a3eeb2d6a78498) by Grega Vrbančič).
- Added fixes for BA algorithms. ([26e8367](https://github.com/NiaOrg/NiaPy/commit/26e83675a2ec4ee36472fe5221886787348bfe96) by Klemen@Haxor).
- Added fixes for flake ([336aafe](https://github.com/NiaOrg/NiaPy/commit/336aafe6aedc562a8a513b60d7c0e99123ef3b0e) by Klemen@Haxor).
- Added some fixes to the examples ([3998385](https://github.com/NiaOrg/NiaPy/commit/399838510dca1f4a13d5d16e224a9cb7c01afb95) by Klemen@Haxor).
- Added some fixes for BA algorithms ([556c136](https://github.com/NiaOrg/NiaPy/commit/556c136d896b04095552147d890bc307d0bb4964) by Klemen@Haxor).
- Added fixed exampels ([7e9cafd](https://github.com/NiaOrg/NiaPy/commit/7e9cafdf32ce59bdb9045f6ca8c751be695eff5c) by Klemen Berkovic).

### Fixed

- Fix ([0c877b3](https://github.com/NiaOrg/NiaPy/commit/0c877b3d818dde8673f5abaff7df752c18fcf2bb) by Grega Vrbančič).
- Fix typo ([1c81db5](https://github.com/NiaOrg/NiaPy/commit/1c81db55f0afa7993bd0b7ff6d1aa03f7279ef0b) by Grega Vrbančič).
- Fix runner exports (#254) ([fbcd30b](https://github.com/NiaOrg/NiaPy/commit/fbcd30b9f10e0c9d3378b0cc3db339e31e743ffb) by Grega Vrbančič).
- Fix GWO maximization ([19a69bb](https://github.com/NiaOrg/NiaPy/commit/19a69bb5e39db9d6a853ac34544734dbc1043b21) by Grega Vrbančič).
- Fix docs styles ([70589cc](https://github.com/NiaOrg/NiaPy/commit/70589cc2139d8ee75af6192940ccee3566a52665) by Grega Vrbančič).
- Fix algorithm utility to work with python2 and add tests ([b69dda7](https://github.com/NiaOrg/NiaPy/commit/b69dda740b5be4c7b239028d18ca79ac3dc4a869) by Grega Vrbančič).

## [2.0.0rc10](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0rc10) - 2019-11-12

<small>[Compare with 2.0.0rc9](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc9...2.0.0rc10)</small>

### Added

- Added some fixes for non ASCII ([9374895](https://github.com/NiaOrg/NiaPy/commit/9374895ba562a157550382c8da7a7d5171ec2dad) by Klemen@Haxor).
- Added fixes for flake ([ae7306b](https://github.com/NiaOrg/NiaPy/commit/ae7306b57e0d298fe0b838e08a1fac56d433e798) by Klemen@Haxor).
- Added new algorithms and test for them ([505d250](https://github.com/NiaOrg/NiaPy/commit/505d250376e16397a5278ea271db0d88bccefd2c) by Klemen@Haxor).
- Added some igneing for flake ([1eafb9f](https://github.com/NiaOrg/NiaPy/commit/1eafb9fc1a37d1edff00282bf5290b3cd0fffb05) by Klemen@Haxor).
- Added fixes for ploting method of convegence graph ([20460fe](https://github.com/NiaOrg/NiaPy/commit/20460fecb8d585dad388a1c63a1cf58c7c269b5d) by Klemen@Haxor).
- Added new tests for tasks and added fix for conv plot ([e92dd26](https://github.com/NiaOrg/NiaPy/commit/e92dd266466ab98666bed62cb1f1b41b40d0df85) by Klemen@Haxor).

### Fixed

- Fix for python 2.7 ([40ab52f](https://github.com/NiaOrg/NiaPy/commit/40ab52f8e3421bbab54a70039ca7e45e81793afb) by Klemen@Haxor).
- Fix unpacking issue ([a93dbeb](https://github.com/NiaOrg/NiaPy/commit/a93dbeb25971c7e5c260791f775ebdea74a7af64) by Grega Vrbančič).
- Fix python2 benchmark instance check ([089ebf7](https://github.com/NiaOrg/NiaPy/commit/089ebf73bccf9c20f0b158f7a7c243fe39f00ca2) by Grega Vrbančič).
- Fix issue with syntax error for python 2.7, add compatibility layer for queue ([d241fe9](https://github.com/NiaOrg/NiaPy/commit/d241fe99f5eeaaa2be8898310252a4f9412873ad) by Grega Vrbančič).

### Removed

- Remove PyLint and cleanup ([4fe4945](https://github.com/NiaOrg/NiaPy/commit/4fe4945debd4aea37419fe5b5413804569844381) by Grega Vrbančič).

## [2.0.0rc9](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0rc9) - 2019-11-11

<small>[Compare with 2.0.0rc8](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc8...2.0.0rc9)</small>

### Fixed

- Fix publish workflow (#236) ([71dfdfb](https://github.com/NiaOrg/NiaPy/commit/71dfdfbd00a4f9bdcead3d7ee243d60e545370c7) by Grega Vrbančič).

## [2.0.0rc8](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0rc8) - 2019-11-11

<small>[Compare with 2.0.0rc7](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc7...2.0.0rc8)</small>

### Fixed

- Fix pypi README (#235) ([fa49027](https://github.com/NiaOrg/NiaPy/commit/fa490270df57827b74acd05305c9ceefb071dda8) by Grega Vrbančič).

## [2.0.0rc7](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0rc7) - 2019-11-11

<small>[Compare with 2.0.0rc6](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc6...2.0.0rc7)</small>

### Fixed

- Fix bump2version (#234) ([ba42770](https://github.com/NiaOrg/NiaPy/commit/ba427700c17742a9930a721dcaacebcd9a8ec118) by Grega Vrbančič).
- Fix bump2version configuration ([6c73cbc](https://github.com/NiaOrg/NiaPy/commit/6c73cbcfda11539f2bc588793f8d32145ac92a55) by Grega Vrbančič).

### Removed

- Remove pylint dependency from Pipfile ([107844b](https://github.com/NiaOrg/NiaPy/commit/107844b44ae6a16bbf63ed964f675059c392e5f2) by Grega Vrbančič).

## [2.0.0rc6](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0rc6) - 2019-11-11

<small>[Compare with 2.0.0rc5](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc5...2.0.0rc6)</small>

### Added

- Added fixes for flake ([7c939d0](https://github.com/NiaOrg/NiaPy/commit/7c939d0f478cd211742e5947e1d7118e613b3239) by Klemen@Haxor).
- Added new fixes for tests. ([d6c518f](https://github.com/NiaOrg/NiaPy/commit/d6c518f49271bad73958c78d00677500de08267a) by Klemen@Haxor).
- Added fixes for tests ([3c8bb50](https://github.com/NiaOrg/NiaPy/commit/3c8bb50f76320bdde9659d328149e06fb665ab41) by Klemen@Haxor).
- Added some fixes for flake ([ef0a038](https://github.com/NiaOrg/NiaPy/commit/ef0a038b1851bbee7f86e459151079a4e616e0a8) by Klemen@Haxor).
- Added fixed runing problems based on docstrings ([cd6a10b](https://github.com/NiaOrg/NiaPy/commit/cd6a10b16bbe5eb3fd2b83728c1cfc08ca170472) by Klemen@Haxor).
- Added new fixes for tests ([2d52403](https://github.com/NiaOrg/NiaPy/commit/2d52403b81b3f108c591d2557a6a10d386c36b0a) by Klemen@Haxor).
- Added updated examples ([a9e46f9](https://github.com/NiaOrg/NiaPy/commit/a9e46f99dd4ce787da01deccba534701e8450458) by Klemen@Haxor).
- Added missing examples for the algorithms ([26af264](https://github.com/NiaOrg/NiaPy/commit/26af2643303455646f773c6c239dc5566f22394c) by Klemen@Haxor).
- Added fixes for SCA algorithm for new interface ([90f6f09](https://github.com/NiaOrg/NiaPy/commit/90f6f09959c25fc0ea3ad5ac1428f2b2d813d233) by Klemen@Haxor).
- Added fixes for MKE algorithm for new interface ([0e6423b](https://github.com/NiaOrg/NiaPy/commit/0e6423b5b3ecb737679ce268774332ad5f15c361) by Klemen@Haxor).
- Added fixes for MFO algorihm for new interface ([22f9a0a](https://github.com/NiaOrg/NiaPy/commit/22f9a0a5a975c1ccd4d1bc6c2ed2a0d4eee0a6ae) by Klemen@Haxor).
- Added fixes for MBO algoirhm for new interface ([56c18b2](https://github.com/NiaOrg/NiaPy/commit/56c18b2f4c99fd3e4368f898ff89390ba5aa6451) by Klemen@Haxor).
- Added fixes for KH algorithm for the new interface ([6003347](https://github.com/NiaOrg/NiaPy/commit/600334789838c741196e9b796a1dcf8ef632fd47) by Klemen@Haxor).
- Added fixes for HS algorithm for new interface ([9a17f44](https://github.com/NiaOrg/NiaPy/commit/9a17f447e0d39e6939a6cde42fbd075ab4f08c8c) by Klemen@Haxor).
- Added fixes for GWO algorithm for new interface ([d3e20e8](https://github.com/NiaOrg/NiaPy/commit/d3e20e8d738e3c40931e146bd6554c1f661ee950) by Klemen@Haxor).
- Added fixes for GSO algorithm for new interface ([4c22207](https://github.com/NiaOrg/NiaPy/commit/4c22207b1cdec0758db14ed6eb8939a89ee5dfb4) by Klemen@Haxor).
- Added fixes for GSA algorithm for new interface ([e14408b](https://github.com/NiaOrg/NiaPy/commit/e14408bdd5080f4fbd09a115038f0247ddd681ee) by Klemen@Haxor).
- Added fixes for GA algorithm for new interface ([6fc51bc](https://github.com/NiaOrg/NiaPy/commit/6fc51bcd84bf4db3b6102bf5578e88b71620260f) by Klemen@Haxor).
- Added fixes for FWA algorihtm for new interface ([de680bb](https://github.com/NiaOrg/NiaPy/commit/de680bb7a29f569703d3d938cda5856213546c21) by Klemen@Haxor).
- Added fixes for FSS algorithm for the new interface ([8310e9e](https://github.com/NiaOrg/NiaPy/commit/8310e9ed926c78f1f4e83f6011de49fcc767ad3f) by Klemen@Haxor).
- Added fixes for FPA algorithm for the new interface ([0cb319b](https://github.com/NiaOrg/NiaPy/commit/0cb319bd7f6bb296c9599d9372c6a84edf6bf6aa) by Klemen@Haxor).
- Added fixes for FOA algorithm for the new interface ([7fb43b1](https://github.com/NiaOrg/NiaPy/commit/7fb43b1abaf942d90783bd652e3d7c44babd4c8c) by Klemen@Haxor).
- Added fixes for FA algorithm for the new interface ([b8c79aa](https://github.com/NiaOrg/NiaPy/commit/b8c79aa671931b3d9235f31de28670b9eaa0a553) by Klemen@Haxor).
- Added fixes for ES algorithms for the new interface ([fbb51ac](https://github.com/NiaOrg/NiaPy/commit/fbb51acd2b3deaa8e0c40499b5d6c5e8a44ddba1) by Klemen@Haxor).
- Added fixes for DE algorithms for the new interface ([2800e0c](https://github.com/NiaOrg/NiaPy/commit/2800e0c4ddc220ef04671025538cd50ce1f0fd3b) by Klemen@Haxor).
- Added fixes for CSO algorihm for the new interface ([483283c](https://github.com/NiaOrg/NiaPy/commit/483283c427257cebe25911e0173277efa5895b19) by Klemen@Haxor).
- Added fixes for CS algorithm for the new interface ([b642ed2](https://github.com/NiaOrg/NiaPy/commit/b642ed25e7aaa5984a24030ec308774728c5382b) by Klemen@Haxor).
- Added fixes for CRO algorihtm for the new interface ([114f9a7](https://github.com/NiaOrg/NiaPy/commit/114f9a7f943102c661d64a851898ac055018aff6) by Klemen@Haxor).
- Added fixes for CA algorithm for the new interface ([1444601](https://github.com/NiaOrg/NiaPy/commit/1444601bc30e7616646175740975129fa570ea5d) by Klemen@Haxor).
- Added fixes for BEA algorithm for new interface ([3adc417](https://github.com/NiaOrg/NiaPy/commit/3adc417f313475f7eba697ea2309d36816472d22) by Klemen@Haxor).
- Added fixes for BA algorithm for new interface ([97e5a14](https://github.com/NiaOrg/NiaPy/commit/97e5a14b807f25329a52e9f37169bf313c03de3c) by Klemen@Haxor).
- Added fixes for PSO algorihm and added new PSO algorithms to the framework ([e83f545](https://github.com/NiaOrg/NiaPy/commit/e83f5451e58f59ab6b5c91ca135e951c7a20d86b) by Klemen@Haxor).
- Added pylint to the makefile ([416d91a](https://github.com/NiaOrg/NiaPy/commit/416d91a25197dee0f2e588798523a3b1b32db5fd) by Klemen@Haxor).
- Added documentation to the benchmarks ([fcafc4f](https://github.com/NiaOrg/NiaPy/commit/fcafc4f58f6398bee4c234434c7ceb3d84066d16) by Klemen@Haxor).
- Added documentation to benchmarks ([e5f534c](https://github.com/NiaOrg/NiaPy/commit/e5f534c079504227edd90fd011dc9512f6f2a18b) by Klemen@Haxor).
- Added some fixes for test functions ([0988707](https://github.com/NiaOrg/NiaPy/commit/0988707cc01dc45d2980c0bb80643f8c48fc84ee) by Klemen@Haxor).
- Added documentation to the ackley funciton ([f9b2830](https://github.com/NiaOrg/NiaPy/commit/f9b283079a57678bd09321fcd184c92c674f9de9) by Klemen@Haxor).
- Added some fixes for alpine function ([03cea49](https://github.com/NiaOrg/NiaPy/commit/03cea4938a7817ebbb6536e1c8fa494323314f32) by Klemen@Haxor).
- Added fixes for ackley function ([6fae029](https://github.com/NiaOrg/NiaPy/commit/6fae029946987c49a63bfadaa75653f435f03e57) by Klemen@Haxor).
- Added fixes for benchmark ([0f2ede3](https://github.com/NiaOrg/NiaPy/commit/0f2ede3559c76547c5c88575433c0a7337cc50df) by Klemen@Haxor).
- Added fixes for utility for the task ([b64a370](https://github.com/NiaOrg/NiaPy/commit/b64a370a30b71603e3e7931566dc681691499899) by Klemen@Haxor).
- Added some fixes for arg parser ([a20be4a](https://github.com/NiaOrg/NiaPy/commit/a20be4a897a499d1204b334a0db3e6837b7d404d) by Klemen@Haxor).
- Added some fixes for runner test ([f2b9f8d](https://github.com/NiaOrg/NiaPy/commit/f2b9f8d90a3f1428cac5525265b559638f28420f) by Klemen@Haxor).
- Added import fix ([d1561c2](https://github.com/NiaOrg/NiaPy/commit/d1561c2f68b75109b8b06bbab245eb4c46a846a6) by Klemen@Haxor).
- Added firxes for utiliy test ([387bffb](https://github.com/NiaOrg/NiaPy/commit/387bffb208085fdd925dc6647a16d5a7f9bd9907) by Klemen@Haxor).
- Added fixes for buld ([e48f50a](https://github.com/NiaOrg/NiaPy/commit/e48f50a7bebef682fc1fc27797bf9ede06613b89) by Klemen@Haxor).
- Added some fixes for return ([a72cb7d](https://github.com/NiaOrg/NiaPy/commit/a72cb7d98f28eb9cbde2d100a6e867a7a23667e8) by Klemen@Haxor).
- Added fix for cyclic import ([5829e33](https://github.com/NiaOrg/NiaPy/commit/5829e33f79b93fa2093655b44e633923d774bf57) by Klemen@Haxor).
- Added fixes for SA algorithm for new interface ([97664c7](https://github.com/NiaOrg/NiaPy/commit/97664c7e76cd83a9d758431b6e185634578f5cb2) by Klemen@Haxor).
- Added fixes for NMM algorithm for new interface ([26910e7](https://github.com/NiaOrg/NiaPy/commit/26910e70188ce6317198c90f863000dc89d0fd41) by Klemen@Haxor).
- Added fixes for HC algorithm for new interface ([2641219](https://github.com/NiaOrg/NiaPy/commit/264121937c79bf7316a36fdab9d87ba1d19f8edf) by Klemen@Haxor).
- Added fixes for ASO algorithm for new interface ([1715bcd](https://github.com/NiaOrg/NiaPy/commit/1715bcd12393473c7da4358283eb495792e643b5) by Klemen@Haxor).
- Added new development algorithm ([fcad87d](https://github.com/NiaOrg/NiaPy/commit/fcad87daea504fe0d3418ac1ede9d3db284ca384) by Klemen@Haxor).
- Added development versions of two algorithms ([7e04413](https://github.com/NiaOrg/NiaPy/commit/7e044138aa204fd57734c5a4828c20543991eeb4) by Klemen@Haxor).
- Added fixes for jDE algorithm for new interface ([61e0bd5](https://github.com/NiaOrg/NiaPy/commit/61e0bd5c365ffe33846a815e23680d0f10ea1de7) by Klemen@Haxor).
- Added fixes for HDE algorithms for new interface ([0b75d5d](https://github.com/NiaOrg/NiaPy/commit/0b75d5d60fbad6d67bb2a1514371b814e19c3c3c) by Klemen@Haxor).
- Added fixes for HBA algorithm for new interface ([6fe0f24](https://github.com/NiaOrg/NiaPy/commit/6fe0f24c226785dbb1a454824d4eeb0a4be03aec) by Klemen@Haxor).
- Added development versions of algorithms to package ([9748819](https://github.com/NiaOrg/NiaPy/commit/9748819847725c9348b74ffc8b446e5185298166) by Klemen@Haxor).
- Added fixes for ABC algorithm for new interface ([9a6bdfd](https://github.com/NiaOrg/NiaPy/commit/9a6bdfdda83f79414379c3dc593a3217176eaa15) by Klemen@Haxor).
- Added some samll updates for error reporting and some other fixes ([194774e](https://github.com/NiaOrg/NiaPy/commit/194774e8b6560711cf1a44559add1681d154c054) by Klemen@Haxor).
- Added updated test case for algorithms ([74859ec](https://github.com/NiaOrg/NiaPy/commit/74859ec48f8f32d9441df463565ebcadf7c4bc52) by Klemen@Haxor).
- Added updated algorithm interface ([769da15](https://github.com/NiaOrg/NiaPy/commit/769da153f74d7ce164cd01b9a845d070d4e3988f) by Klemen@Haxor).
- add 3.8 python version to CI ([31014c2](https://github.com/NiaOrg/NiaPy/commit/31014c20d041f2c5ee665b8a31f656c30d57ec7f) by Grega Vrbančič).
- Added Cat Swarm Optimization algorithm (#216) ([a49e283](https://github.com/NiaOrg/NiaPy/commit/a49e283fb3346546f5e37a1eb64235e49b92d06a) by mihaelmika).

### Fixed

- Fix for MTS algorihm for new interface ([d987ec9](https://github.com/NiaOrg/NiaPy/commit/d987ec90565382187e2fcce2f79b81caa69299c1) by Klemen@Haxor).
- Fixes comments in runner.py (#225) ([749dcdb](https://github.com/NiaOrg/NiaPy/commit/749dcdbdc8e08b1bc21ee68d6ac9091eab410f8b) by Grega Vrbančič). Related issues/PRs: [#211](https://github.com/NiaOrg/NiaPy/issues/211), [#211](https://github.com/NiaOrg/NiaPy/issues/211)
- fix comment. replace mutation and crossover with uniform one. (#223) ([ac3fd06](https://github.com/NiaOrg/NiaPy/commit/ac3fd06327018bffa3d1723fe80110d376372939) by Grega Vrbančič).
- fix runner nRuns issue (#222) ([aa984fa](https://github.com/NiaOrg/NiaPy/commit/aa984faf14774a93236c7ef6dd52f9b10d25038c) by Grega Vrbančič).
- Fixed unused import. ([5b1db5e](https://github.com/NiaOrg/NiaPy/commit/5b1db5e5f68512ad0414d4f165f131471fe22ffd) by RokPot).

### Removed

- remove python 3.8 target, due to incompatibility issues with scipy and numpy libraries. ([4e5adca](https://github.com/NiaOrg/NiaPy/commit/4e5adca1b17da223968348ee3ddfc3689fe9f97a) by Grega Vrbančič).
- remove class which is not algorithm from list. ([bf6d5cd](https://github.com/NiaOrg/NiaPy/commit/bf6d5cdd5a2c204382194440a53fe1d9cd4b0e22) by Grega Vrbančič).

## [2.0.0rc5](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0rc5) - 2019-05-06

<small>[Compare with 2.0.0rc4](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc4...2.0.0rc5)</small>

### Added

- added CS example in README ([428a1f2](https://github.com/NiaOrg/NiaPy/commit/428a1f239078df348eca50740369d1450faa2ff1) by firefly-cpp).
- Added fixes for fpa ([179f6e8](https://github.com/NiaOrg/NiaPy/commit/179f6e81f20c908637d791a0355c7185cbbe2713) by Klemen Berkovic).
- Added fix for python 2.7.15 ([10a48fb](https://github.com/NiaOrg/NiaPy/commit/10a48fb5908f55135c7851f8045a515768243cfc) by KlemenLapTop).
- Added new version of files with fixes. ([b520f7f](https://github.com/NiaOrg/NiaPy/commit/b520f7f9592dc28daec393d5daed2d30c3d5b88d) by KlemenLapTop).
- Added fixes for python2 ([590a330](https://github.com/NiaOrg/NiaPy/commit/590a33016da4cd0d92f64170f5167dd28cab5467) by KlemenLapTop).
- Added new version of file ([1e671df](https://github.com/NiaOrg/NiaPy/commit/1e671df861960d9c4e59c01209affa85046139d4) by Klemen Berkovic).
- Added fixes for pylint ([db47fd9](https://github.com/NiaOrg/NiaPy/commit/db47fd9653797615f6a63ef698234bff53ad47a8) by Klemen Berkovic).
- Added new version of flies ([4f93edf](https://github.com/NiaOrg/NiaPy/commit/4f93edf3ace976902f4fb348135811c21e12e497) by Klemen Berkovic).
- Added fixes ([e9aa5ef](https://github.com/NiaOrg/NiaPy/commit/e9aa5ef2d2ce16bcb663c69e2e10f47612964e4e) by KlemenLapTop).
- Added fixes for documentation, algorithms and tests ([7c82353](https://github.com/NiaOrg/NiaPy/commit/7c823530c9649da9266c5fff19c2c75292c3776f) by Klemen Berkovic).
- Added new version of files ([40644e8](https://github.com/NiaOrg/NiaPy/commit/40644e88c789057fbd651ef85ee5ff58249deae7) by KlemenLapTop).
- Added new versions of files. ([71efc4f](https://github.com/NiaOrg/NiaPy/commit/71efc4f78efce7a1837c30344edd3fc06410f345) by Klemen Berkovic).
- Added new version of files. ([041b18f](https://github.com/NiaOrg/NiaPy/commit/041b18f021ef244223790d30927012c4603ce1a2) by Klemen Berkovic).
- Added new version of file. ([2822e07](https://github.com/NiaOrg/NiaPy/commit/2822e07f76ac98e67d656aa944db8088abd64007) by Klemen Berkovic).
- Added fixes for ABC algorithm. ([fa792b6](https://github.com/NiaOrg/NiaPy/commit/fa792b62618955767daa23d8fb5db3bebda08ecb) by Klemen Berkovic).
- Added documentation fixes and new fixes for new population initialization. ([bfee01b](https://github.com/NiaOrg/NiaPy/commit/bfee01beef0e5330153115e6d870a57fdb4377c3) by KlemenLapTop).
- Added new documentation and fixes for new interaface used. ([043616b](https://github.com/NiaOrg/NiaPy/commit/043616b8f235b032336bbb1a0cff1d940c5ed810) by KlemenLapTop).
- Added new doumentation strigs and some fixes ([92aa1b4](https://github.com/NiaOrg/NiaPy/commit/92aa1b4a2f1cf52280f874c72f3ab7414936d3de) by KlemenLapTop).
- Added new fixes and documentation ([75f5f51](https://github.com/NiaOrg/NiaPy/commit/75f5f516b2a78d52a1a9f89ae55772bf5a6bf1be) by Klemen Berkovic).
- Added new documentation strings ([094f7e3](https://github.com/NiaOrg/NiaPy/commit/094f7e377ca8f03dfacc584ffcacdbc453df2762) by KlemenLapTop).
- Added documentations ([b4fdf79](https://github.com/NiaOrg/NiaPy/commit/b4fdf79eb7f8416799992764cbfdb7d5a69f589d) by Klemen Berkovic).
- Added new documentation fixes ([bc07a15](https://github.com/NiaOrg/NiaPy/commit/bc07a15d847f1f047dc5c00d3d3576cfd11b8582) by KlemenLapTop).
- Added new docoumentation and some fixes to algorithms ([0b649bc](https://github.com/NiaOrg/NiaPy/commit/0b649bc4a7ad0d21db2a5fb2b971f84c5c9e3680) by Klemen Berkovic).
- Added fixes for new Algorithm interface ([fa78942](https://github.com/NiaOrg/NiaPy/commit/fa78942d3e6ee2c8faf6cd8352fa7d43dd88c8de) by KlemenLapTop).
- Added fixes for new interface with genrator ([02f6ef1](https://github.com/NiaOrg/NiaPy/commit/02f6ef103c8db6db2c3e4de97b2161d6a28a9b60) by KlemenLapTop).
- Added fixes for new interface ([f70b0ea](https://github.com/NiaOrg/NiaPy/commit/f70b0ea047357f0d8830f56f2854fb5059be38e7) by KlemenLapTop).
- Added fixes to main interfaces so now we use generator ([2201eb3](https://github.com/NiaOrg/NiaPy/commit/2201eb374ef1a9ec8997c08fc971692900387ae2) by KlemenLapTop).
- Added fixes for yiealding and population initialization ([3c759ed](https://github.com/NiaOrg/NiaPy/commit/3c759ed26d1a849c3675cc37afd834b91d1cf825) by KlemenLapTop).
- Added fix for maximization ([468e040](https://github.com/NiaOrg/NiaPy/commit/468e0407685d1a0bf5d529cab41654629dea252a) by KlemenLapTop).
- Added some fixes ([709fca0](https://github.com/NiaOrg/NiaPy/commit/709fca0cdd170db451685139f4e5aa726a66877a) by Klemen_HomeHome_Home).
- Added fix based on tests ([a0befa8](https://github.com/NiaOrg/NiaPy/commit/a0befa83fb2ce426f27ba39916cce9b5a5802aa9) by Klemen_HomeHome_Home).
- Added new alogithm ([1257d52](https://github.com/NiaOrg/NiaPy/commit/1257d52219afe2fee4c122e85f48b3c3cb58c609) by Klemen Berkovic).
- Added pylint fixes ([fe2a83b](https://github.com/NiaOrg/NiaPy/commit/fe2a83b697736568a32d4c4a813254e0bc4edd23) by Klemen).
- Added new task and fix of parameters for DE algorith ([7897e7b](https://github.com/NiaOrg/NiaPy/commit/7897e7bc4ff7fe7c27a5431280390707af4ce4c6) by Klemen Berkovic).
- Added missing files ([d1d2c74](https://github.com/NiaOrg/NiaPy/commit/d1d2c745aeeb09f9329b9e3f219235970c15c4fa) by Klemen Berkovic).
- Added fixes for some algoritms ([64357ae](https://github.com/NiaOrg/NiaPy/commit/64357ae450ee2659d353a503e8438aeed81c07eb) by Klemen Berkovic).
- add scandir dev dependency (#176) ([e2b9f76](https://github.com/NiaOrg/NiaPy/commit/e2b9f76059b1aa408274c552519d5943bdf9fa6c) by Grega Vrbančič).
- Added pydocstyle fixes ([f8c2da9](https://github.com/NiaOrg/NiaPy/commit/f8c2da93fb69388f2e01111618272b4c30a53a81) by Klemen).
- Added missing space between operator ([224b2c4](https://github.com/NiaOrg/NiaPy/commit/224b2c48d6093981dae3290cf817a7e0a65b1f3d) by Klemen).
- Added new fixses for pylint ([038d95e](https://github.com/NiaOrg/NiaPy/commit/038d95ed5f6aee10a66003d237620185912b695f) by Klemen).
- Added small fixes for pycodestyle ([fc7ba6c](https://github.com/NiaOrg/NiaPy/commit/fc7ba6c48ae1c8de18193d315d8b45e4d6e291ed) by Klemen).
- Added fixes for pylint errors and warnings ([63569ae](https://github.com/NiaOrg/NiaPy/commit/63569ae90d9b44357fafdc20a666a973ab5d210f) by Klemen).
- Added fixes for new algorithms ([f98d68d](https://github.com/NiaOrg/NiaPy/commit/f98d68dd0efd8978db635abcbf2dc2ddca8cbc35) by Klemen).
- Added CS algorithm and test for this algorithm ([c16ad16](https://github.com/NiaOrg/NiaPy/commit/c16ad16110ec981b0ba0b315c2caf6e13e29f33c) by Klemen Berkovic).
- Added new CRO algorithm with tests for this algorithm ([5c5a885](https://github.com/NiaOrg/NiaPy/commit/5c5a885267cfe6664fd9a8d3ca51199a0a5c665b) by Klemen Berkovic).

### Fixed

- fix setup.py ([2999557](https://github.com/NiaOrg/NiaPy/commit/29995577608eeb48a4dd0d1becbfe81a014625a3) by Grega Vrbančič).
- fixed example ([0588f22](https://github.com/NiaOrg/NiaPy/commit/0588f228691a6ae32450319076abb1b1d08d8326) by firefly-cpp).
- Fixes (#203) ([a40ac08](https://github.com/NiaOrg/NiaPy/commit/a40ac08a4c06a13019ec5e39cc137461884928b0) by Klemen).
- fix pyup config ([fc300f0](https://github.com/NiaOrg/NiaPy/commit/fc300f05bd68cd800573afd6f96e6e0399fa6103) by Grega Vrbančič).
- fixed test and replaced todo ([d635cca](https://github.com/NiaOrg/NiaPy/commit/d635cca702578e3eaa462bbbd43d93b86613bf3b) by Luka).
- Fixes ([871bc4e](https://github.com/NiaOrg/NiaPy/commit/871bc4eec4fb036ac5009080a7ba4bf5b1e0347b) by KlemenLapTop).
- fix contributors table ([fd4ba4b](https://github.com/NiaOrg/NiaPy/commit/fd4ba4b85d512fbe29a900da7e08c4cd58a35aaf) by Grega Vrbančič).
- Fixed some DE algorithms ([522b191](https://github.com/NiaOrg/NiaPy/commit/522b19176ef2c0986bdcc8da15126d6283d6b722) by Klemen Berkovic).
- Fix for pylint for python 3.7 ([fb8339f](https://github.com/NiaOrg/NiaPy/commit/fb8339fa6a7dec336ae025cf5fdfd698d43e4d21) by Klemen).
- fix ([5d9ca06](https://github.com/NiaOrg/NiaPy/commit/5d9ca06395c366327de63d36168b27f2a24bb1bc) by firefly-cpp).
- Fixes for pydocstyle ([7cc574e](https://github.com/NiaOrg/NiaPy/commit/7cc574e4e1438e52f46ab767c81c252e719d0d36) by Klemen).
- Fixes for pylint ([d308ec7](https://github.com/NiaOrg/NiaPy/commit/d308ec7e1dbb5039c1639fe61948b55891aaa539) by Klemen).
- fix scrutinizer python version ([22a09b2](https://github.com/NiaOrg/NiaPy/commit/22a09b2f4cfeedb4082b71cc7d6879804fe667dc) by Grega Vrbančič).
- fix dependency issue for matplotlib on python 2.7.* ([6914538](https://github.com/NiaOrg/NiaPy/commit/6914538bf60b874129707d34988fcf7234d82263) by Grega Vrbančič).
- fix dependency issue with matplotlib ([7329cf9](https://github.com/NiaOrg/NiaPy/commit/7329cf9d2e9c6b014608ae9ad922caadbaa8f6a1) by Grega Vrbančič).

### Changed

- changed source of random generation, tests added ([0a23957](https://github.com/NiaOrg/NiaPy/commit/0a239575225a5b35c8e68e491f84840b84efe952) by Luka Pečnik).

### Removed

- Removed old files ([8c7636e](https://github.com/NiaOrg/NiaPy/commit/8c7636ea598a70c49bd17f9e434b30852b93b311) by KlemenLapTop).
- Remove unused algorithms from main files ([f9f576d](https://github.com/NiaOrg/NiaPy/commit/f9f576ddcd70d8c00e108ce7144dbd7121edb04a) by KlemenLapTop).
- Removed some bolted code ([f9968a7](https://github.com/NiaOrg/NiaPy/commit/f9968a7177a4b51a6d71c4e8a1a9cae33e4eb196) by KlemenLapTop).

## [2.0.0rc4](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0rc4) - 2018-11-30

<small>[Compare with 2.0.0rc3](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc3...2.0.0rc4)</small>

### Fixed

- fix dependencies versions. version bump to 2.0.0rc4 ([9e12d63](https://github.com/NiaOrg/NiaPy/commit/9e12d632a32b24c24652627d65a141f956050e2f) by Grega Vrbančič).

## [2.0.0rc3](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0rc3) - 2018-11-30

<small>[Compare with 2.0.0rc2](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc2...2.0.0rc3)</small>

### Added

- Added iterations counter to some of the algorithms ([08dfff6](https://github.com/NiaOrg/NiaPy/commit/08dfff60d9c4fe7d68e9d431f6ff9358e7781442) by Klemen).
- Added fixes for stopping conditions ([c7ee5be](https://github.com/NiaOrg/NiaPy/commit/c7ee5be49be552f528c6e7a7ce46c55e425c1215) by Klemen).
- Added stopping conditions ([6fc77f9](https://github.com/NiaOrg/NiaPy/commit/6fc77f9597762ebeac51d9274c10bda712768b3e) by Klemen).
- added package ([26f6196](https://github.com/NiaOrg/NiaPy/commit/26f61962747a24e2a81efdecc8deb5fc5aa928bf) by firefly-cpp).
- added mfo to readme ([a05c979](https://github.com/NiaOrg/NiaPy/commit/a05c9799ac4ce3fb2ff0f0893f2bf7087977f536) by kivancguckiran).
- added moth flame optimizer ([8cd6586](https://github.com/NiaOrg/NiaPy/commit/8cd6586a24630cd206fe73b8984edc2589abfa3e) by kivancguckiran).
- Add conda recipe ([27d19af](https://github.com/NiaOrg/NiaPy/commit/27d19af26186be27ba0fb09059e210e13fb3dd1b) by GregaVrbancic).
- Added new tests ([0e36e41](https://github.com/NiaOrg/NiaPy/commit/0e36e41abc49a37fa6cece5895cb714a86c5e537) by Klemen).
- Added python 3.7 environment to build systems ([cd372af](https://github.com/NiaOrg/NiaPy/commit/cd372afa940ce162cb7245e6ca3de646c5a6b435) by Klemen).
- Added dependencie for python environment ([887ee7b](https://github.com/NiaOrg/NiaPy/commit/887ee7b53cff07537cc52665cf00544dbe162f3c) by Klemen).
- Added dependecies ([376620f](https://github.com/NiaOrg/NiaPy/commit/376620ff105262568d4847f30d821b0a27384098) by Klemen).
- Added fixes for algorithms and added new tests ([56eba2a](https://github.com/NiaOrg/NiaPy/commit/56eba2a11d0249f9080334d0a9b63a27f0e8de67) by Klemen).
- Added authos for new algorithms and some algorithm fixes ([464efad](https://github.com/NiaOrg/NiaPy/commit/464efad069820d245a453c58fd871eadfff0c504) by Klemen).
- Added new interfaces for scaling the task ([fcc03ac](https://github.com/NiaOrg/NiaPy/commit/fcc03ac9036ea2773f5dadab5766a41dd8f2dcef) by Klemen).
- Added fixes for algorithms and new implementations of new algorithms ([feaf5bf](https://github.com/NiaOrg/NiaPy/commit/feaf5bfc4c29eb45894057f4d208cc0e65551640) by Klemen).
- Added new test cases ([a0ad8da](https://github.com/NiaOrg/NiaPy/commit/a0ad8da5e48595a8fcb39c61ea2c08e0298f244f) by Klemen).
- Added tests ([6f7b8fa](https://github.com/NiaOrg/NiaPy/commit/6f7b8fa80db5a76f5e9882e7cc10b529c96c3994) by Klemen).
- Added multiple seed option ([fc29c13](https://github.com/NiaOrg/NiaPy/commit/fc29c1301b534a11c182f366ae7076e20a4d1b38) by Klemen).

### Fixed

- fixes ([1a1dd63](https://github.com/NiaOrg/NiaPy/commit/1a1dd632816696d48730bd165c0073686314ef08) by firefly-cpp).
- fix travis.yml ([7f8f35e](https://github.com/NiaOrg/NiaPy/commit/7f8f35efcc0c376880bd443eae1f7106ae53ab0d) by Grega Vrbančič).
- fix travis config for python 3.7 ([0d92488](https://github.com/NiaOrg/NiaPy/commit/0d92488ced9b6eada3e6408ed54c955d200f7c82) by Grega Vrbančič).
- fix meta.yaml to build generic  anaconda package ([953432e](https://github.com/NiaOrg/NiaPy/commit/953432e078d7714be663f8b06d680ccecd776493) by Grega Vrbančič).
- fixes recipe. add envs for ci tests. etc ([b165b73](https://github.com/NiaOrg/NiaPy/commit/b165b73c906cf19abceef94ca458848f23d12e6b) by Grega Vrbančič).
- Fixes for return when stopping criteria when searching for maxima of problem ([1344f58](https://github.com/NiaOrg/NiaPy/commit/1344f58764785f0d19dac9c0e82117badc57482b) by Klemen).
- Fixed issue where worse conditions are accepted. ([c82f43e](https://github.com/NiaOrg/NiaPy/commit/c82f43ea53c49ea916c5d27373d5d02b4f3e32ca) by kivanc guckiran).
- Fix for random number ([8c430c9](https://github.com/NiaOrg/NiaPy/commit/8c430c97a1b91a2a06c544d6a1ad22dfde8ce0e2) by Klemen).

### Changed

- Changed usage of print to logger printing ([8f86c41](https://github.com/NiaOrg/NiaPy/commit/8f86c41b99421f5cb4aefc1d8c8e2d2f3301c888) by Klemen).

### Removed

- remove 3.7 env because of unsupported some dev dependencies ([061de34](https://github.com/NiaOrg/NiaPy/commit/061de340f6ce0ede0a5c62a701f928aadba632c5) by Grega Vrbančič).
- Removed newer verison of Python ([8a83382](https://github.com/NiaOrg/NiaPy/commit/8a83382be9a17b75c66e5f4f20b3699cd20fd596) by Klemen).

## [2.0.0rc2](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0rc2) - 2018-08-30

<small>[Compare with 2.0.0rc1](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc1...2.0.0rc2)</small>

## [2.0.0rc1](https://github.com/NiaOrg/NiaPy/releases/tag/2.0.0rc1) - 2018-08-30

<small>[Compare with 1.0.1](https://github.com/NiaOrg/NiaPy/compare/1.0.1...2.0.0rc1)</small>

### Added

- Added implementation of hybrid algorithm ([35745e3](https://github.com/NiaOrg/NiaPy/commit/35745e35e84004179346c72c988171c1ffd7d30b) by Klemen).
- Added names of benchmarks ([16e0f40](https://github.com/NiaOrg/NiaPy/commit/16e0f400b5a0134edc7bde77566c7fe38092ed3a) by Klemen).
- Added fix for version testing ([079ca9b](https://github.com/NiaOrg/NiaPy/commit/079ca9bab6129b0074258962ad9db666f4b0efd9) by Klemen).
- Added new benchmark functions and added fixes ([774c9a8](https://github.com/NiaOrg/NiaPy/commit/774c9a8f423ef8e73f075195486e6c1255f66f7e) by Klemen).
- Added new Hybrid algorithms ([b6c50ed](https://github.com/NiaOrg/NiaPy/commit/b6c50edb526cfc37663f43e56f1599e2df28c876) by Klemen).
- Added fixes for new location of argparser ([2008541](https://github.com/NiaOrg/NiaPy/commit/2008541853a88ace0ff40da752f84230f3ee82c1) by Klemen).
- Added interface static method for getting name ([e5ff6e6](https://github.com/NiaOrg/NiaPy/commit/e5ff6e6e72a18f499dda8d57fcbb1b0f1e5b895e) by Klemen).
- Added algorithm fix and fix cli parser ([eb14da1](https://github.com/NiaOrg/NiaPy/commit/eb14da1bf6464cf02533b56f642dc2456c177cf6) by Klemen).
- Added CEC2014 and CEC2015 competitions ([89b952e](https://github.com/NiaOrg/NiaPy/commit/89b952e5674bd4c19ac71a8671d57ced5837ab32) by Klemen).
- Added tests ([da3ef73](https://github.com/NiaOrg/NiaPy/commit/da3ef73345ff5012a98fb0bdc41ff278ffeb366e) by Klemen).
- added test algorithm ([f327d79](https://github.com/NiaOrg/NiaPy/commit/f327d79ed13c5003d7abffa40aefb7f1b5323219) by Klemen).
- Added cec14 data and test functions ([8a80036](https://github.com/NiaOrg/NiaPy/commit/8a80036957c7b80ceaa833ad45a3677a8c9d8627) by Klemen).
- Added full implementation of CMA-ES ([c6f3dcc](https://github.com/NiaOrg/NiaPy/commit/c6f3dcc11888d94cb9f1b58c2ee8567b7b9a61f4) by Klemen).
- Added CMA-ES algorithm ([62b33b5](https://github.com/NiaOrg/NiaPy/commit/62b33b59dd15f78aec3871b20a7a4b6c277ac43d) by Klemen).
- Added run example for simulated annealing ([e7e6888](https://github.com/NiaOrg/NiaPy/commit/e7e68880c3d929a76711370e3490eb9b04b8d90e) by Klemen).
- add docs dependency ([5078413](https://github.com/NiaOrg/NiaPy/commit/5078413d5e0d324b0db9a985c5db5d1d35830891) by GregaVrbancic).
- add missing dependences in Pipfile. add documentation section in the docs. add other algorithms packackage to the documentation ([753636d](https://github.com/NiaOrg/NiaPy/commit/753636db504df615c2c1d9285f9af035115de4fa) by GregaVrbancic).
- Added new ASO algorithm and added fix for FA algorithm ([78ccfd0](https://github.com/NiaOrg/NiaPy/commit/78ccfd046ed873de5f41f05db70bc68e643eae23) by Klemen).
- Added dependencies for coverage ([d3e9181](https://github.com/NiaOrg/NiaPy/commit/d3e91818ed5c80ef6f3ff2c0e1ad96c22be85602) by Klemen).
- added coverage dependencies ([4297bfd](https://github.com/NiaOrg/NiaPy/commit/4297bfd1b015c51bfd654846e7728718fa9e824c) by Klemen).
- Added Gravitational search algorithm ([88821a2](https://github.com/NiaOrg/NiaPy/commit/88821a28b5407aebe1a55517b629576c00d3c3c8) by Klemen).
- Added new examples. ([3706b6b](https://github.com/NiaOrg/NiaPy/commit/3706b6bfb6e88e534782f166e96959f1d1254ce0) by Klemen).
- Added fixses for ES1p1 algorithm for python2 ([d087755](https://github.com/NiaOrg/NiaPy/commit/d0877559fca014ffd41dff4e671a73e9e6494c5e) by Klemen).
- Added new dependencies and some Makefile fixes ([6e20425](https://github.com/NiaOrg/NiaPy/commit/6e204253d42f3660424b4dd001b1752ad6fb1c68) by Klemen).
- Added new tests and code style fix ([93f4cfe](https://github.com/NiaOrg/NiaPy/commit/93f4cfe474351a06ce530dc909a5b49b0bf7db34) by Klemen).
- Added jde with population reduction ([6c0a21f](https://github.com/NiaOrg/NiaPy/commit/6c0a21f3c65790e43da3cf531bfe299bc75f9947) by Flyzoor).
- Added implementation of MTSv1 algorithm ([3c9295a](https://github.com/NiaOrg/NiaPy/commit/3c9295a32d7753ae02c4bb4352687de9baf2b3a8) by Klemen).
- added to list of Contributors ([efdc701](https://github.com/NiaOrg/NiaPy/commit/efdc7015be8e5b005a38195b91863e903bbc196a) by Flyzoor).
- added IHC and SA algorithms ([f1d780d](https://github.com/NiaOrg/NiaPy/commit/f1d780deea83535de0fc3729551089cb4e18a78d) by Flyzoor).
- Added hillclimb and simulated anealing ([bfcc001](https://github.com/NiaOrg/NiaPy/commit/bfcc001a8e2ef5c348d2c91f3ee74721c0c5e97a) by jan.popic).
- Added MTS algorithm ([f25d3c3](https://github.com/NiaOrg/NiaPy/commit/f25d3c3cc50b5a16d25e34d2fd440fa9cadd5bc1) by Klemen).
- Added new NMM algorithm ([bbdb2e2](https://github.com/NiaOrg/NiaPy/commit/bbdb2e2276d823b7dafaffb96ff9fe0fd62e9137) by Klemen).
- Added new tests, fixes for pylint and fixes for algorithms ([b444b9f](https://github.com/NiaOrg/NiaPy/commit/b444b9fea9127e595e7206f97e3a9dee1ae47803) by Klemen).
- Added new dymFWA algorithm ([cfb739b](https://github.com/NiaOrg/NiaPy/commit/cfb739bd5247aa14fb6de7bc00061fbdbc89635e) by Klemen).
- Added new algorithm FWA and EFWA ([5413454](https://github.com/NiaOrg/NiaPy/commit/5413454623221f3cae325b1c7e66dd53c5fc09f7) by Klemen).
- Added matlab code implementation for KH algorithm ([414d523](https://github.com/NiaOrg/NiaPy/commit/414d523ce5a0b9c0db1f9aaa889c64b1ae209dd6) by Klemen).
- Added new fixes and implementation from matlab. ([f60645b](https://github.com/NiaOrg/NiaPy/commit/f60645b48fac85ed977b5b5a99fb186b8683a075) by Klemen).
- Added random generators to Algorithm ([65c200f](https://github.com/NiaOrg/NiaPy/commit/65c200f1ec416d00771e62694fb6443d2b1e73eb) by Klemen).
- Added Krill herd alogrithm ([9a088ff](https://github.com/NiaOrg/NiaPy/commit/9a088ffba4e10b706d22cb2021f3abf5cfe0dca6) by Klemen).
- Added option for maxsimization of objective function ([1b0ef65](https://github.com/NiaOrg/NiaPy/commit/1b0ef65d4b9aa3212d2107884b4af182087cede0) by Klemen).
- Added new  examples in benchmark functions ([78a604e](https://github.com/NiaOrg/NiaPy/commit/78a604ee3ad4936c35b244e6684af14e96077989) by Klemen).
- Added new test function and tests for them ([20a8a00](https://github.com/NiaOrg/NiaPy/commit/20a8a008082d9748734108af6f5144a08bfca616) by Klemen).
- Added some new selection operators for GA ([8d9d998](https://github.com/NiaOrg/NiaPy/commit/8d9d9982bd64933a8167d821dc2d8aec95ed8c7d) by Klemen).
- Added new test funcitons ([54d3185](https://github.com/NiaOrg/NiaPy/commit/54d3185941b30caf5d20842d79f80d6aa7b39a41) by Klemen).
- Added Glowworm Swarm Optimization algorithm with fixes ([4a80bcd](https://github.com/NiaOrg/NiaPy/commit/4a80bcd18bfcf74d0befb4692172d22a27df8146) by Klemen).
- Added new algorinh SCA and added some fixes for tests ([3439628](https://github.com/NiaOrg/NiaPy/commit/3439628e300f72c3f5c8fba3ceee33a26f875910) by Klemen).
- Added new class for population idividual ([7fe2385](https://github.com/NiaOrg/NiaPy/commit/7fe2385f1f6d7e9cacdd933843a622f9285e3457) by Klemen).
- Added Evolution Strategy algorith ([0076a37](https://github.com/NiaOrg/NiaPy/commit/0076a37469918088b3ac06622170a32d46f9b41f) by Klemen).
- Added new task for ploting and printing solutions of the algorithm run ([c305277](https://github.com/NiaOrg/NiaPy/commit/c305277ff4df90cc5541250abc9f6422d4beb247) by Klemen).
- Added MKEv3 algorithm and new tests ([45ed378](https://github.com/NiaOrg/NiaPy/commit/45ed3782017769ed6fb6234055ebfe9607324c53) by Klemen).
- added some mkev3 implementaation ([3c3bcb5](https://github.com/NiaOrg/NiaPy/commit/3c3bcb55fb2c1b8075ea973951978595b2910745) by Klemen).
- Added new algorithm ([9b38024](https://github.com/NiaOrg/NiaPy/commit/9b380244f3a3a7586f88d0b535a234246bc478e2) by Klemen).
- Added new tests ([8f44fb0](https://github.com/NiaOrg/NiaPy/commit/8f44fb07678652c310d57c97e833dc7fb354be31) by Klemen).
- Added new mutation stategy for DE algorithm. ([da61277](https://github.com/NiaOrg/NiaPy/commit/da61277bc64ed50c4fc8e222318bf0fc62886251) by Klemen).
- Added new interface implementation ([dfa20de](https://github.com/NiaOrg/NiaPy/commit/dfa20de2584e100d99fbe75bca466e5857577b48) by Klemen).
- Added Algorithm implementation to ArtificialBeeColonyAlgorithm and test fixes ([4da4f79](https://github.com/NiaOrg/NiaPy/commit/4da4f791a1b39996782c8b2c2d530f4ec2dd7867) by Klemen).
- Added pylint disable settings ([7787e53](https://github.com/NiaOrg/NiaPy/commit/7787e5395068b8ea779ff238f6b2243737841b3b) by Klemen).
- Added new benchmark functions and test for new benchmark functions ([4298ef7](https://github.com/NiaOrg/NiaPy/commit/4298ef786936bd758456232b52dae8b096540d1a) by Klemen).
- Added new alogorithms to algorithm factory ([bb88610](https://github.com/NiaOrg/NiaPy/commit/bb88610cd14658030fe949df6b68ae48aac1be9d) by Klemen).
- Added new algorih with run example and tests for the algorithm ([8ccb4ef](https://github.com/NiaOrg/NiaPy/commit/8ccb4ef1eb6599da542f1f5622e0ac0c8802989f) by Klemen).
- Added camel algorithm with run example and tests for the algorithm ([5aefddd](https://github.com/NiaOrg/NiaPy/commit/5aefdddad5858bc2a7c8aa34ed516ceb9827fa82) by Klemen).
- Added new algoritm interface, added new test class and added new commiters ([fc8b5a1](https://github.com/NiaOrg/NiaPy/commit/fc8b5a11ff48213a67421009e92f59d86dfcd4d8) by Klemen).
- Added visualization for run_fa.py ([3c55ba9](https://github.com/NiaOrg/NiaPy/commit/3c55ba9f6cf7fda8c87127aab92fafd2dba591b6) by rhododendrom).

### Fixed

- Fixes ([607d678](https://github.com/NiaOrg/NiaPy/commit/607d6789693cb7fc3cbe96b3a94f8e5fb895c864) by Klemen).
- Fixes for structure change ([a2f7a02](https://github.com/NiaOrg/NiaPy/commit/a2f7a026d6a7f83c2604ee20abb505ce40c0a0ca) by Klemen).
- Fixes for CMA-ES ([9a0052b](https://github.com/NiaOrg/NiaPy/commit/9a0052bf7751f4e39a2d7999372cdfc18263eb49) by Klemen).
- Fix for tabu search ([435fa44](https://github.com/NiaOrg/NiaPy/commit/435fa44f328514bcf31735f6aa0dc4f42eccffc0) by Klemen).
- Fix for simulated annealing algorithm ([8d29ca4](https://github.com/NiaOrg/NiaPy/commit/8d29ca495d977611b0fa60f2037c035676adf9ee) by Klemen).
- Fixed readme and added Tabu search algorithm ([fd030c7](https://github.com/NiaOrg/NiaPy/commit/fd030c7b153ef267222de3d76fd5cce303cae944) by Klemen).
- fix rtd conf ([63544aa](https://github.com/NiaOrg/NiaPy/commit/63544aa8e1bb6c097bcae0d26fa16d8861a8dfca) by GregaVrbancic).
- fix pipfile ([91e6100](https://github.com/NiaOrg/NiaPy/commit/91e6100dec6ada52b7ecd4d047b863cddba44678) by GregaVrbancic).
- fix codestyle ([69e1cea](https://github.com/NiaOrg/NiaPy/commit/69e1ceaeb22dd3fc781f547e199b51943688717d) by GregaVrbancic).
- fix documentation comments to render properly in algorithms package ([bb846c4](https://github.com/NiaOrg/NiaPy/commit/bb846c41d4b103cae5c09b26375c307de074af1d) by GregaVrbancic).
- fixed formating of benchmark comments to properrly render documentation. ([bfc20d1](https://github.com/NiaOrg/NiaPy/commit/bfc20d177cf1a340de935eddb286ea02527548e4) by GregaVrbancic).
- fix dependencies listing in docs ([0883374](https://github.com/NiaOrg/NiaPy/commit/08833745ef1b63d6ff0040496d8a858a2a745863) by GregaVrbancic).
- Fix for dynFWA and added new dynFWA-G algorithm ([4945793](https://github.com/NiaOrg/NiaPy/commit/494579346032d0c2e74105770e87a053d730d056) by Klemen).
- Fixes for Gravitational search algorithm ([6425225](https://github.com/NiaOrg/NiaPy/commit/64252257b130a810f83682a53fd17b9a7972d338) by Klemen).
- Fix for ES(1+ 1) and moved new implementation of jDE ([50c64d0](https://github.com/NiaOrg/NiaPy/commit/50c64d0dd43ac4b5fdb5fdf6a80204f17a9d6a25) by Klemen).
- Fix of NMM algorithm ([4be9921](https://github.com/NiaOrg/NiaPy/commit/4be9921b62685472263ee70019bbf802001c49ed) by Klemen).
- Fix KH ([ec9e0d4](https://github.com/NiaOrg/NiaPy/commit/ec9e0d42e02c298016654beea5e2e96588bfdfb1) by Klemen).
- Fixes for KH algorithm ([13138b9](https://github.com/NiaOrg/NiaPy/commit/13138b9944fa992fb16645087cfc08f667032b4e) by Klemen).
- Fixed problem type usage in code ([5950feb](https://github.com/NiaOrg/NiaPy/commit/5950feb4b10a5a6d4f5ed5912f5cca3cc28d7014) by Klemen).
- Fixes for ES algorithms ([a0a377b](https://github.com/NiaOrg/NiaPy/commit/a0a377b7f586dd82a25525387347b661497e6330) by Klemen).
- Fixed problem in SCA algorithm, added beter solution fixing method ([ce83ad3](https://github.com/NiaOrg/NiaPy/commit/ce83ad30de6d81647c9e672ab95a91d7f9ff6c81) by Klemen).
- Fixes for GA algorithm. ([4b1229b](https://github.com/NiaOrg/NiaPy/commit/4b1229b23c542aa4c734cdead502305d8f3a05d7) by Klemen).
- Fix updating current position for particles in MKE algorithm ([32edd7e](https://github.com/NiaOrg/NiaPy/commit/32edd7e38849d4fa8083a7839108e27418d0efeb) by Klemen).
- Fixed DE algorithm and full implementation of mutational strategys ([1fddef9](https://github.com/NiaOrg/NiaPy/commit/1fddef95a7fb60dd1187afd60f51a7e82d38a6be) by Klemen).
- Fixes for pylint tests ([8550edd](https://github.com/NiaOrg/NiaPy/commit/8550edd764190086dd4934e2d2650bb7df5fa712) by Klemen).
- Fixes for pycodestyle ([c08c5b0](https://github.com/NiaOrg/NiaPy/commit/c08c5b019f4413bf4c5155e1620b78b8ca9ac8ce) by Klemen).
- Fixes for pylint ([2241eb3](https://github.com/NiaOrg/NiaPy/commit/2241eb3b88ca83eb73ba5c61baa786eaaf8bbf5f) by Klemen).
- fix failing build ([a20a84f](https://github.com/NiaOrg/NiaPy/commit/a20a84f0cba5d64df1f57d6bb88d828cdd0e827e) by GregaVrbancic).
- Fixed DE evaluations counter ([2ee5a31](https://github.com/NiaOrg/NiaPy/commit/2ee5a31a73d4a78b7386bbb1d3d35cc17cdf0a53) by Uroš Mlakar).
- Fix renamed PyPI package ([9eab232](https://github.com/NiaOrg/NiaPy/commit/9eab232f64bd2f0337ba874e9bb382db0b51cb8a) by Jace Browning).

### Removed

- Removed build files for cec competions ([f3f82df](https://github.com/NiaOrg/NiaPy/commit/f3f82df4e4f8def79a5c2ceb48ec0869aa7efb62) by Klemen).

## [1.0.1](https://github.com/NiaOrg/NiaPy/releases/tag/1.0.1) - 2018-03-21

<small>[Compare with 1.0.0](https://github.com/NiaOrg/NiaPy/compare/1.0.0...1.0.1)</small>

### Added

- add dependencies list to README with link to development dependencies list. ([35046d3](https://github.com/NiaOrg/NiaPy/commit/35046d37cff92e213c08e6bc678a0eb2e5246792) by GregaVrbancic).

### Fixed

- fix ([20148a9](https://github.com/NiaOrg/NiaPy/commit/20148a97f43ddbf3958af59d0d35547e749cf51e) by lucijabrezocnik).
- fix paper title ([3fdd630](https://github.com/NiaOrg/NiaPy/commit/3fdd630d6d3a41936a4f0ff3a68f53d6619d5b2c) by GregaVrbancic).
- fix paper styling ([8e8df85](https://github.com/NiaOrg/NiaPy/commit/8e8df85c42955fe2ed467fc302ee6c864c73fc25) by GregaVrbancic).

## [1.0.0](https://github.com/NiaOrg/NiaPy/releases/tag/1.0.0) - 2018-02-28

<small>[Compare with 1.0.0rc2](https://github.com/NiaOrg/NiaPy/compare/1.0.0rc2...1.0.0)</small>

## [1.0.0rc2](https://github.com/NiaOrg/NiaPy/releases/tag/1.0.0rc2) - 2018-02-28

<small>[Compare with 1.0.0rc1](https://github.com/NiaOrg/NiaPy/compare/1.0.0rc1...1.0.0rc2)</small>

## [1.0.0rc1](https://github.com/NiaOrg/NiaPy/releases/tag/1.0.0rc1) - 2018-02-28

<small>[Compare with 0.1.3a2](https://github.com/NiaOrg/NiaPy/compare/0.1.3a2...1.0.0rc1)</small>

### Added

- add scripts for running all examples ([8de916b](https://github.com/NiaOrg/NiaPy/commit/8de916bfaa2591945233b48d05886eca0938fb06) by GregaVrbancic).

### Fixed

- fix algorithms docs ([d885664](https://github.com/NiaOrg/NiaPy/commit/d885664e3ac1a31cf63263a7b16962a1d17c9aab) by GregaVrbancic).
- fix README.rst ([667b018](https://github.com/NiaOrg/NiaPy/commit/667b018199683058136f6f4e67e4932ac7413f46) by GregaVrbancic).
- fix cs code style ([a145abf](https://github.com/NiaOrg/NiaPy/commit/a145abfd82d9548aedaf0b71c1d594b16d2b0e79) by Grega Vrbančič).

### Changed

- changes ([951a224](https://github.com/NiaOrg/NiaPy/commit/951a224aad100fbfb1c3b9f44a7c7b7348ab7df6) by firefly-cpp).

## [0.1.3a2](https://github.com/NiaOrg/NiaPy/releases/tag/0.1.3a2) - 2018-02-26

<small>[Compare with 0.1.3a1](https://github.com/NiaOrg/NiaPy/compare/0.1.3a1...0.1.3a2)</small>

### Fixed

- fixes PyPI project description style ([1fb9b90](https://github.com/NiaOrg/NiaPy/commit/1fb9b9033dccc0bb72e7672455c0c2da6545119b) by GregaVrbancic).

## [0.1.3a1](https://github.com/NiaOrg/NiaPy/releases/tag/0.1.3a1) - 2018-02-26

<small>[Compare with 0.1.2a4](https://github.com/NiaOrg/NiaPy/compare/0.1.2a4...0.1.3a1)</small>

### Fixed

- fixes image issue in PyPI project description ([bf90995](https://github.com/NiaOrg/NiaPy/commit/bf90995232af990e920a2ba2009594a4fc5da787) by GregaVrbancic).

## [0.1.2a4](https://github.com/NiaOrg/NiaPy/releases/tag/0.1.2a4) - 2018-02-26

<small>[Compare with 0.1.2a3](https://github.com/NiaOrg/NiaPy/compare/0.1.2a3...0.1.2a4)</small>

### Fixed

- fixes build scripts. version bump. ([8dda8e5](https://github.com/NiaOrg/NiaPy/commit/8dda8e5cc8c9a44bb0ec7ea51028d3f1a9008a7b) by GregaVrbancic).

## [0.1.2a3](https://github.com/NiaOrg/NiaPy/releases/tag/0.1.2a3) - 2018-02-26

<small>[Compare with 0.1.2a2](https://github.com/NiaOrg/NiaPy/compare/0.1.2a2...0.1.2a3)</small>

### Fixed

- fixes PyPI project description. version bump. ([f0c7b5c](https://github.com/NiaOrg/NiaPy/commit/f0c7b5c1bac6743e5e03c676286980af931bd3af) by GregaVrbancic).

## [0.1.2a2](https://github.com/NiaOrg/NiaPy/releases/tag/0.1.2a2) - 2018-02-26

<small>[Compare with 0.1.2a1](https://github.com/NiaOrg/NiaPy/compare/0.1.2a1...0.1.2a2)</small>

## [0.1.2a1](https://github.com/NiaOrg/NiaPy/releases/tag/0.1.2a1) - 2018-02-26

<small>[Compare with first commit](https://github.com/NiaOrg/NiaPy/compare/cd5a1ff3e1c9f426fde8b40a625abc654c5434c2...0.1.2a1)</small>

### Added

- add getting started guide ([df35aed](https://github.com/NiaOrg/NiaPy/commit/df35aed68a9d811f813749acee810fb2b60cd87b) by Grega Vrbančič).
- added test for PSO ([5a38f5e](https://github.com/NiaOrg/NiaPy/commit/5a38f5e490783581193ddc62d087811c4fe800b1) by firefly-cpp).
- add testing section to documentation ([c7e87bb](https://github.com/NiaOrg/NiaPy/commit/c7e87bba5b7fd8bd0765a02e1f403f870b55b74f) by GregaVrbancic).
- add documentation for support ([7d3542d](https://github.com/NiaOrg/NiaPy/commit/7d3542d7596a154ecc027046ab29c98384599756) by GregaVrbancic).
- add NiaPy logo to index ([20d09c3](https://github.com/NiaOrg/NiaPy/commit/20d09c3b0e299966b6710a9119621c5f1e752e32) by GregaVrbancic).
- adding documentation ([ae0285a](https://github.com/NiaOrg/NiaPy/commit/ae0285aba97c692fdf571bd722d678e95d888a1a) by GregaVrbancic).
- add full sphinx documentation structure. ([4a3495a](https://github.com/NiaOrg/NiaPy/commit/4a3495a791657a739170e3c965b8e31ff4e0ba7f) by GregaVrbancic).
- add basic class documentation for algorithms ([3878ff1](https://github.com/NiaOrg/NiaPy/commit/3878ff1db474b534df3b122f9c7eea497a98ca02) by GregaVrbancic).
- add .readthedocs.yml ([3351859](https://github.com/NiaOrg/NiaPy/commit/3351859e34b387a1abaa9fccf40df2790a7a0cc6) by GregaVrbancic).
- add basic documentation structure ([91ea6c9](https://github.com/NiaOrg/NiaPy/commit/91ea6c9ee5e920281caeefbbb14916ab85d22b10) by GregaVrbancic).
- add basic documentation using Sphinx ([a553637](https://github.com/NiaOrg/NiaPy/commit/a553637fde03e0611f2d8715c28205ac241bd9f6) by GregaVrbancic).
- add MinGW guide ([a25c743](https://github.com/NiaOrg/NiaPy/commit/a25c74329b20878f971ea2f7a3f85461a144f1a0) by GregaVrbancic).
- add os compatibillity fixes. ([600abd6](https://github.com/NiaOrg/NiaPy/commit/600abd6923629d09afe5cd6abf059ba593206e9e) by GregaVrbancic).
- add some mingw installation guide text ([14f24ac](https://github.com/NiaOrg/NiaPy/commit/14f24ac606316593331d9efc5a6b15aa95c3ec14) by GregaVrbancic).
- add beginning of begginers guide. ([b9bb231](https://github.com/NiaOrg/NiaPy/commit/b9bb23186edcaab2244c911fbd3ff5bbaf541219) by Grega Vrbančič).
- Add ABC example to README.md ([44f58f0](https://github.com/NiaOrg/NiaPy/commit/44f58f047cfc252359f4813b74f7d53de0211602) by Grega Vrbančič).
- add basic latex export ([3ed416a](https://github.com/NiaOrg/NiaPy/commit/3ed416a695636a64b51dfa75638219415f835dc6) by GregaVrbancic).
- add comment of arguments for fpa.py ([cb973fb](https://github.com/NiaOrg/NiaPy/commit/cb973fb908dd42981b1715ada3014430d424a132) by rhododendrom).
- add tabulate dependency. ([d34352e](https://github.com/NiaOrg/NiaPy/commit/d34352eab56f4ad1a1bb69d2637673153d668dc7) by GregaVrbancic).
- add runner export to xlsx ([ad347e9](https://github.com/NiaOrg/NiaPy/commit/ad347e9443746845bbf12c0c53d63eea4228b50e) by GregaVrbancic).
- add runner fixes. add runner export to json ([43a8f00](https://github.com/NiaOrg/NiaPy/commit/43a8f0082c20439077cf4413a334156f017177b1) by GregaVrbancic).
- add abc to runner ([b1157c1](https://github.com/NiaOrg/NiaPy/commit/b1157c1943a1ed6077a04d8c8a32bce1bdfc9f55) by GregaVrbancic).
- add entries in README.md ([1ad4bd0](https://github.com/NiaOrg/NiaPy/commit/1ad4bd013d16659a157fa31c61931ec92012be3b) by GregaVrbancic).
- add schwefel variation implementations. ([2e9ff89](https://github.com/NiaOrg/NiaPy/commit/2e9ff89b1af22af2bf72eb492385878a7b2e357f) by GregaVrbancic).
- add whitley function implementation ([8d05b28](https://github.com/NiaOrg/NiaPy/commit/8d05b28a69029f7c377dbd5e42e6edbca30cdf3f) by GregaVrbancic).
- add contributors list to README.md ([7b2c59a](https://github.com/NiaOrg/NiaPy/commit/7b2c59a373c5b67539bfdc36cc58ae686c259b1f) by Grega Vrbančič).
- Added jDE,PSO,ABC,GA(buggy code) ([0f1e3a6](https://github.com/NiaOrg/NiaPy/commit/0f1e3a690153c12d696b3a35e7db4a15c067981d) by Uroš Mlakar).
- add support for all algorithms in Runner. add example usage with test. ([fe37e41](https://github.com/NiaOrg/NiaPy/commit/fe37e41ae2a2978b9416e8aa663f10c37e4e3773) by GregaVrbancic).
- add support for custom benchmark in runner. ([25f3b4f](https://github.com/NiaOrg/NiaPy/commit/25f3b4f54f133caca6c65d4bebc955974715a794) by GregaVrbancic).
- add support for DE algorithm ([b5e3559](https://github.com/NiaOrg/NiaPy/commit/b5e3559900255736671a3dbd7d0fdd04d47c10fe) by Grega Vrbančič).
- add basic structure for runner ([20e4f29](https://github.com/NiaOrg/NiaPy/commit/20e4f291aed300984ed92cb73f93a30a4a422fb8) by GregaVrbancic).
- add modified algorithm implementation  (#17) ([b39ade5](https://github.com/NiaOrg/NiaPy/commit/b39ade59922e77897ae703afed09f1248dd3aba8) by Grega Vrbančič).
- add fpa example. update README.md with example. ([f9c33ec](https://github.com/NiaOrg/NiaPy/commit/f9c33ec320a4acac1f8991d123fd97a438b95995) by GregaVrbancic).
- add benchmarks module ([9d22ae6](https://github.com/NiaOrg/NiaPy/commit/9d22ae63c566893585aea6e3f0a64116ef1ffada) by GregaVrbancic). 	modified: NiaPy/benchmarks/sphere.py, 	new file: NiaPy/benchmarks/__init__.py
- add missing test file ([9a9c510](https://github.com/NiaOrg/NiaPy/commit/9a9c510295d459ee7e5dd0bfe4f757d4f4ace282) by GregaVrbancic).
- add simple test ([d241db1](https://github.com/NiaOrg/NiaPy/commit/d241db16e7848186387a86755b30da1b855ee6a8) by GregaVrbancic).
- add PR and issue templates. add some documentation ([f528731](https://github.com/NiaOrg/NiaPy/commit/f528731fa3a227485df1dddce0c4710d42ad8ca3) by Grega Vrbančič).
- added reference for DE ([dfab1a6](https://github.com/NiaOrg/NiaPy/commit/dfab1a634ab8b9ecc9ab3e26c802bdd34d6b2c50) by firefly-cpp).
- add needed dependencies (#7) ([8c5564c](https://github.com/NiaOrg/NiaPy/commit/8c5564c11c9affd9e8f025cb3b4f909a1c839331) by Grega Vrbančič).
- adding flower pollination algorithm ([0fec37f](https://github.com/NiaOrg/NiaPy/commit/0fec37f9483f0bf0a4fab625356ad3a41028c685) by rhododendrom).
- add hybrid bat algorithm implementation with example ([2c86e04](https://github.com/NiaOrg/NiaPy/commit/2c86e043717e01bac591d435b8cf6f02fd40ecb9) by GregaVrbancic).
- add content to README.md ([6c153a8](https://github.com/NiaOrg/NiaPy/commit/6c153a849b16a1063dd8385b35f036467757f888) by GregaVrbancic).
- add 2.7.14 python environment to .travis.yml ([abbcb45](https://github.com/NiaOrg/NiaPy/commit/abbcb45474024700e7a90d33ebc35d07e5be7f94) by GregaVrbancic).
- add featuring algorithms in README.md ([56b3891](https://github.com/NiaOrg/NiaPy/commit/56b3891821b33f241bc88b2d599afa7be92336fa) by GregaVrbancic).
- add disclaimer to README.md ([893a1b9](https://github.com/NiaOrg/NiaPy/commit/893a1b93348586cd9719d3152856205e2e8f9c0d) by GregaVrbancic).

### Fixed

- fix ([8bdee89](https://github.com/NiaOrg/NiaPy/commit/8bdee890fcd529c64c33839c1836db94d0eb3803) by Lucija Brezočnik).
- fix code for python versions compatibillity ([94d605f](https://github.com/NiaOrg/NiaPy/commit/94d605fe14da9cd9b471ca5bb86d78aec5e8ed6c) by GregaVrbancic).
- fix call method ([219d691](https://github.com/NiaOrg/NiaPy/commit/219d691d337c1dadc7cd4daea0a8e1bbf45b2fb3) by GregaVrbancic).
- fix code style issues ([44eeb0b](https://github.com/NiaOrg/NiaPy/commit/44eeb0b3f6113e876da0e5d67f623a6dd0c8b6a0) by GregaVrbancic).
- fix build ([f8dab84](https://github.com/NiaOrg/NiaPy/commit/f8dab84a9a84c6bb5a9315ca07c3052edee53309) by Lucija Brezočnik).
- fix docs ([e9c4c60](https://github.com/NiaOrg/NiaPy/commit/e9c4c608bb4fc7bea49524da84004a5d16d7a929) by Grega Vrbančič).
- fixes on jDE ([ef5dfcf](https://github.com/NiaOrg/NiaPy/commit/ef5dfcf6607b61602cf6ca2a25b61c4a3fdd1342) by firefly-cpp).
- fixes ([f4b2673](https://github.com/NiaOrg/NiaPy/commit/f4b2673a60f2076ebb012fefc02c480fb98a3c4f) by Grega Vrbančič).
- fix code style ([06d7c71](https://github.com/NiaOrg/NiaPy/commit/06d7c7189b6e952dd4fe37cc8e3d785ced2013c0) by Grega Vrbančič).
- Fixed some problems in CS ([062855b](https://github.com/NiaOrg/NiaPy/commit/062855ba0473cfb9e08f1d587ad8f4edec04c2c9) by rhododendrom).
- fix auto build docs ([ecf9a4e](https://github.com/NiaOrg/NiaPy/commit/ecf9a4e347ddad8d7f306c84d6b400db4b22a397) by GregaVrbancic).
- fix docs build ([97359ea](https://github.com/NiaOrg/NiaPy/commit/97359ea27e18938f6358563d26acf0db55ad52ec) by GregaVrbancic).
- fix indent ([b56c412](https://github.com/NiaOrg/NiaPy/commit/b56c412700b9e741a02ff3fa62a68edde3eae9be) by lucijabrezocnik).
- fix codestyle ([b3bc7ab](https://github.com/NiaOrg/NiaPy/commit/b3bc7abee38f744daaccce48d007c3f610081de0) by Grega Vrbančič).
- fixing codestyle ([6f7de3b](https://github.com/NiaOrg/NiaPy/commit/6f7de3b203607fa2ae4bccea50fa80c066c925dc) by Grega Vrbančič).
- Fixed evals, added cuckoo search ([372ddbe](https://github.com/NiaOrg/NiaPy/commit/372ddbe8998b3fc18439688ae860308410ee92e2) by Uroš Mlakar).
- fix issues ([dbf2c1f](https://github.com/NiaOrg/NiaPy/commit/dbf2c1f9b76aa6193cdabe4dac93ba191218d5b1) by Lucija Brezočnik).
- fix setup.py ([a86d191](https://github.com/NiaOrg/NiaPy/commit/a86d191198cb9cf3dbc78218278ae0e1e64f3339) by GregaVrbancic).
- fix division by 0 ([0e9e112](https://github.com/NiaOrg/NiaPy/commit/0e9e1124a72e36f0b6aaf5114da137e9e619eba6) by GregaVrbancic).
- fix latex export ([6f8895d](https://github.com/NiaOrg/NiaPy/commit/6f8895ddc3a5ba8c53a51ba2c83080fe1f6f9af6) by GregaVrbancic).
- fix code style of function tests ([d37a920](https://github.com/NiaOrg/NiaPy/commit/d37a920283b8310dcfc32550941d76718cf25192) by GregaVrbancic).
- fixed ([d27d2c8](https://github.com/NiaOrg/NiaPy/commit/d27d2c8aafd9b42bcc76b00cbde850de2d318ab9) by lucijabrezocnik).
- fix code style syntax ([613bd03](https://github.com/NiaOrg/NiaPy/commit/613bd03ac1275f09cb4f9e1888929f5296a20a45) by Grega Vrbančič).
- fix merge ([1253298](https://github.com/NiaOrg/NiaPy/commit/1253298405498701c0468dac60e2cd06542a9a2a) by GregaVrbancic).
- fix code style and comment ([116ff3a](https://github.com/NiaOrg/NiaPy/commit/116ff3a7c8e0bba50e1bb12b01681208e79b0247) by GregaVrbancic).
- fix bounds for sphere function ([d669d11](https://github.com/NiaOrg/NiaPy/commit/d669d11ab9904b576251e5a9a2a47c0bc8e10b93) by GregaVrbancic).
- fix issues with benchmarks. ([58badd2](https://github.com/NiaOrg/NiaPy/commit/58badd2ad4c5565751339a9118aba04a1826ee0e) by GregaVrbancic).
- fix logger ([f6ac839](https://github.com/NiaOrg/NiaPy/commit/f6ac839ffdd6fc2ff31148d0dcbf28916f335c64) by GregaVrbancic).
- fix old class notation ([a1bc347](https://github.com/NiaOrg/NiaPy/commit/a1bc347752dae41222da5dff3c9958348bc39354) by GregaVrbancic).
- fix test code style ([4a4df88](https://github.com/NiaOrg/NiaPy/commit/4a4df88bbea889b066e02a6704d46e64945d7886) by GregaVrbancic).
- fixing indentation ([c80aa38](https://github.com/NiaOrg/NiaPy/commit/c80aa38fd3aa8bd4988867c3af8c0d84a170cae5) by firefly-cpp).

### Changed

- changes in PSO ([e3f0066](https://github.com/NiaOrg/NiaPy/commit/e3f00661facb32f0c08fd17ea5e450dea62d80c9) by firefly-cpp).
- changes in DE & jDE ([b579a8a](https://github.com/NiaOrg/NiaPy/commit/b579a8ab418001d5360d086cf0e5d99dc9eef745) by rhododendrom).
- changes in CS ([30cd1af](https://github.com/NiaOrg/NiaPy/commit/30cd1aff1ee688c3f217abb232f8bc428dd158d1) by rhododendrom).
- changes in README ([df761d8](https://github.com/NiaOrg/NiaPy/commit/df761d8d57392357f58b3fa1ca84278de12a1a13) by firefly-cpp).
- changes in FA, HBA ([f6685cf](https://github.com/NiaOrg/NiaPy/commit/f6685cfd903c94d5ca7fe5314a45c66d74c6b84c) by firefly-cpp).
- changed FPA ([6c9f445](https://github.com/NiaOrg/NiaPy/commit/6c9f4458bb2b69270aca552a887c6b46e351a863) by firefly-cpp).
- changed gwo ([246d84e](https://github.com/NiaOrg/NiaPy/commit/246d84e01b268c6188cbcb36d38ce23918efd8f5) by firefly-cpp).
- changes ([512d290](https://github.com/NiaOrg/NiaPy/commit/512d2903fec7dbd3a2bb90e53ae517d578903870) by firefly-cpp).

### Removed

- remove print ([ab9582f](https://github.com/NiaOrg/NiaPy/commit/ab9582fcab234d9e0e173ce1ea229880d1fdb618) by firefly-cpp).
- remove tabulate dependency ([9ed388b](https://github.com/NiaOrg/NiaPy/commit/9ed388b82ff17da0646997c5983fa2cbe3864fd0) by GregaVrbancic).

## [2.5.1](https://github.com/NiaOrg/NiaPy/releases/tag/2.3.1) - 2024-05-17

<small>[Compare with v2.3.0](https://github.com/NiaOrg/NiaPy/compare/v2.3.0...2.3.1)</small>

### Fixed

- fix: workflow for publishing to pypi ([9e61439](https://github.com/NiaOrg/NiaPy/commit/9e61439fb080b72deec22e8e96c7bd20772b981a) by Grega Vrbančič).

## [v2.3.0](https://github.com/NiaOrg/NiaPy/releases/tag/v2.3.0) - 2024-05-17
## [v2.2.0](https://github.com/NiaOrg/NiaPy/releases/tag/v2.2.0) - 2024-05-17

<small>[Compare with 2.1.0](https://github.com/NiaOrg/NiaPy/compare/2.1.0...v2.2.0)</small>

### Added

- add example code ([de3a522](https://github.com/NiaOrg/NiaPy/commit/de3a5229dfd366634ab0321e6421ba9817519450) by zStupan).

### Removed

- Remove TestingTask class ([d783f69](https://github.com/NiaOrg/NiaPy/commit/d783f69f6049c9baa6dc79189c47e1ac16d96a75) by zStupan).

## [2.1.0](https://github.com/NiaOrg/NiaPy/releases/tag/2.1.0) - 2023-12-19

<small>[Compare with 2.0.5](https://github.com/NiaOrg/NiaPy/compare/2.0.5...2.1.0)</small>

### Added

- Add repology badge ([6d56ff5](https://github.com/NiaOrg/NiaPy/commit/6d56ff579d42c5a4960f7ff5e7d482628bdb3967) by Iztok Fister Jr).
- Added pyproject.toml and poetry lock ([f459f56](https://github.com/NiaOrg/NiaPy/commit/f459f56152fa8da1e027d125233f44931706bff0) by zStupan).
- added before_run and after_run callbacks. added a reference to the algorithm in Callback class ([f54f7c2](https://github.com/NiaOrg/NiaPy/commit/f54f7c2008a20eee90ce1447406bfd7e3fa9dcab) by zStupan).
- added callback example ([ea82514](https://github.com/NiaOrg/NiaPy/commit/ea82514dff8aa252652c7f7dd7ad059d91721c92) by zStupan).
- Added callbacks, removed the run_task and iteration_generator methods, moved functionallity to Algorithm.run ([cc08dac](https://github.com/NiaOrg/NiaPy/commit/cc08dac1163f96bb6ee2ed394a333ebe730b2582) by zStupan).

### Fixed

- fixed tests ([a9e68b4](https://github.com/NiaOrg/NiaPy/commit/a9e68b4f9f3926aaa5ee586c0fc69a0fc597bf90) by zStupan).
- fix pypi workflow ([5966cf3](https://github.com/NiaOrg/NiaPy/commit/5966cf330a89ec282008d0395cab47e4261b7e89) by zStupan).
- fix docs warnings ([ab71ddc](https://github.com/NiaOrg/NiaPy/commit/ab71ddcd5b840fdc4032eeec44d37f9be8be91c0) by zStupan).

### Removed

- removed unused files ([a48d1ff](https://github.com/NiaOrg/NiaPy/commit/a48d1ffd342aea27dbb1f81780acca7ed8fddce5) by zStupan).
- remove pytest-custom-exit-code plugin ([90a15ed](https://github.com/NiaOrg/NiaPy/commit/90a15ed1b9cb85c399616370d9f76f182ef59f43) by zStupan).


## [2.0.5](https://github.com/NiaOrg/NiaPy/tree/2.0.5) (2023-03-26)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.4...2.0.5)

**Closed issues:**

- Dataframe to Excel -- not working [\#396](https://github.com/NiaOrg/NiaPy/issues/396)
- Bump version to 2.0.3 [\#392](https://github.com/NiaOrg/NiaPy/issues/392)
- RUN Beyond the Metaphor An Efficient Optimization Algorithm Based on Runge Kutta Method [\#388](https://github.com/NiaOrg/NiaPy/issues/388)

**Merged pull requests:**

- fixed exporting to excel [\#397](https://github.com/NiaOrg/NiaPy/pull/397) ([zStupan](https://github.com/zStupan))

## [2.0.4](https://github.com/NiaOrg/NiaPy/tree/2.0.4) (2022-11-20)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.3...2.0.4)

**Closed issues:**

- Make problem [\#394](https://github.com/NiaOrg/NiaPy/issues/394)

**Merged pull requests:**

- Update dependencies [\#395](https://github.com/NiaOrg/NiaPy/pull/395) ([zStupan](https://github.com/zStupan))

## [2.0.3](https://github.com/NiaOrg/NiaPy/tree/2.0.3) (2022-09-03)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.2...2.0.3)

**Fixed bugs:**

- AttributeError: 'NoneType' object has no attribute 'copy' [\#393](https://github.com/NiaOrg/NiaPy/issues/393)

**Closed issues:**

- Draft a new release [\#387](https://github.com/NiaOrg/NiaPy/issues/387)
- L-SHADE algorithm [\#386](https://github.com/NiaOrg/NiaPy/issues/386)
- Can not control the number of max\_evals or max\_iters [\#376](https://github.com/NiaOrg/NiaPy/issues/376)
- Graphical user interface \(GUI\) for NiaPy  [\#330](https://github.com/NiaOrg/NiaPy/issues/330)

**Merged pull requests:**

- Installation instructions for NixOS [\#389](https://github.com/NiaOrg/NiaPy/pull/389) ([firefly-cpp](https://github.com/firefly-cpp))

## [2.0.2](https://github.com/NiaOrg/NiaPy/tree/2.0.2) (2022-05-22)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.1...2.0.2)

**Closed issues:**

- all-contributors [\#375](https://github.com/NiaOrg/NiaPy/issues/375)

**Merged pull requests:**

- L-SHADE implementation [\#390](https://github.com/NiaOrg/NiaPy/pull/390) ([AlesGartner](https://github.com/AlesGartner))
- Update docs [\#385](https://github.com/NiaOrg/NiaPy/pull/385) ([zStupan](https://github.com/zStupan))
- Installation instructions for Alpine linux users [\#384](https://github.com/NiaOrg/NiaPy/pull/384) ([firefly-cpp](https://github.com/firefly-cpp))
- Fix get\_parameters [\#383](https://github.com/NiaOrg/NiaPy/pull/383) ([zStupan](https://github.com/zStupan))

## [2.0.1](https://github.com/NiaOrg/NiaPy/tree/2.0.1) (2022-03-05)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.0...2.0.1)

**Implemented enhancements:**

- Installation instructions for Arch Linux users [\#373](https://github.com/NiaOrg/NiaPy/issues/373)

**Closed issues:**

- Whale Optimization Algorithm \(WOA\) and Sparrow Search Algorithm \(SSA\) implementation [\#378](https://github.com/NiaOrg/NiaPy/issues/378)
- raise ValueError\('Newlines are not allowed'\) [\#371](https://github.com/NiaOrg/NiaPy/issues/371)
- Logging not working if optimization type set to maximization  [\#367](https://github.com/NiaOrg/NiaPy/issues/367)
- ConalgTestCase related tests warnings [\#364](https://github.com/NiaOrg/NiaPy/issues/364)
- Correct naming of Michalewicz functions [\#361](https://github.com/NiaOrg/NiaPy/issues/361)
- Second stable release [\#359](https://github.com/NiaOrg/NiaPy/issues/359)

**Merged pull requests:**

- docs: add firefly-cpp as a contributor for platform [\#382](https://github.com/NiaOrg/NiaPy/pull/382) ([allcontributors[bot]](https://github.com/apps/allcontributors))
- docs: add carlosal1015 as a contributor for platform [\#381](https://github.com/NiaOrg/NiaPy/pull/381) ([allcontributors[bot]](https://github.com/apps/allcontributors))
- Modify convergence plotting [\#380](https://github.com/NiaOrg/NiaPy/pull/380) ([zStupan](https://github.com/zStupan))
- Update Algorithms.md [\#377](https://github.com/NiaOrg/NiaPy/pull/377) ([firefly-cpp](https://github.com/firefly-cpp))
- Add instructions for install from AUR [\#374](https://github.com/NiaOrg/NiaPy/pull/374) ([carlosal1015](https://github.com/carlosal1015))
- Fix setup error [\#372](https://github.com/NiaOrg/NiaPy/pull/372) ([zStupan](https://github.com/zStupan))
- Add nice badge for showing the total downloads of this package [\#370](https://github.com/NiaOrg/NiaPy/pull/370) ([firefly-cpp](https://github.com/firefly-cpp))
- Add incremental testing to main workflow supported with cache [\#369](https://github.com/NiaOrg/NiaPy/pull/369) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Improve CI [\#368](https://github.com/NiaOrg/NiaPy/pull/368) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Add pytest-testmon to reduce the execution time of tests. [\#366](https://github.com/NiaOrg/NiaPy/pull/366) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Fix clonalg implementation [\#365](https://github.com/NiaOrg/NiaPy/pull/365) ([zStupan](https://github.com/zStupan))
- Refactor/fix michalewicz name [\#363](https://github.com/NiaOrg/NiaPy/pull/363) ([sisco0](https://github.com/sisco0))
- Refactor/fix py typos [\#362](https://github.com/NiaOrg/NiaPy/pull/362) ([sisco0](https://github.com/sisco0))

## [2.0.0](https://github.com/NiaOrg/NiaPy/tree/2.0.0) (2021-12-27)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc18...2.0.0)

**Fixed bugs:**

- BA implementation bug [\#352](https://github.com/NiaOrg/NiaPy/issues/352)

**Closed issues:**

- Remove vim comments [\#349](https://github.com/NiaOrg/NiaPy/issues/349)
- Infinity test problem is a duplicate of Csendes [\#347](https://github.com/NiaOrg/NiaPy/issues/347)
- Add a citation.cff file [\#346](https://github.com/NiaOrg/NiaPy/issues/346)

**Merged pull requests:**

- Do not package the tests [\#358](https://github.com/NiaOrg/NiaPy/pull/358) ([firefly-cpp](https://github.com/firefly-cpp))
- Add badge for Fedora [\#356](https://github.com/NiaOrg/NiaPy/pull/356) ([firefly-cpp](https://github.com/firefly-cpp))
- Fixed flake8 versions [\#355](https://github.com/NiaOrg/NiaPy/pull/355) ([zStupan](https://github.com/zStupan))
- Maximization example corrected [\#354](https://github.com/NiaOrg/NiaPy/pull/354) ([firefly-cpp](https://github.com/firefly-cpp))
- Fixed BA [\#353](https://github.com/NiaOrg/NiaPy/pull/353) ([zStupan](https://github.com/zStupan))
- Loa algorithm [\#351](https://github.com/NiaOrg/NiaPy/pull/351) ([AljoM](https://github.com/AljoM))
- Removed vim comments [\#350](https://github.com/NiaOrg/NiaPy/pull/350) ([zStupan](https://github.com/zStupan))
- Remove infinity test problem and add missing test problems to docs [\#348](https://github.com/NiaOrg/NiaPy/pull/348) ([zStupan](https://github.com/zStupan))
- Fixed csendes function. [\#345](https://github.com/NiaOrg/NiaPy/pull/345) ([zStupan](https://github.com/zStupan))

## [2.0.0rc18](https://github.com/NiaOrg/NiaPy/tree/2.0.0rc18) (2021-08-18)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc17...2.0.0rc18)

**Closed issues:**

- BA, CS and FA implementations are incorrect [\#341](https://github.com/NiaOrg/NiaPy/issues/341)
- ModuleNotFoundError: No module named 'NiaPy' [\#339](https://github.com/NiaOrg/NiaPy/issues/339)
- Add Problems.md file [\#332](https://github.com/NiaOrg/NiaPy/issues/332)
- Add an example/guide showing how to solve a real-world problem  [\#215](https://github.com/NiaOrg/NiaPy/issues/215)

**Merged pull requests:**

- docs: add andrazperson as a contributor for code [\#343](https://github.com/NiaOrg/NiaPy/pull/343) ([allcontributors[bot]](https://github.com/apps/allcontributors))
- Fix various algorithms [\#342](https://github.com/NiaOrg/NiaPy/pull/342) ([zStupan](https://github.com/zStupan))
- Initial implementation of Clonal Selection Algorithm [\#340](https://github.com/NiaOrg/NiaPy/pull/340) ([andrazperson](https://github.com/andrazperson))
- docs: add firefly-cpp as a contributor for question, test [\#337](https://github.com/NiaOrg/NiaPy/pull/337) ([allcontributors[bot]](https://github.com/apps/allcontributors))
- Add Python 3.10 tag [\#336](https://github.com/NiaOrg/NiaPy/pull/336) ([firefly-cpp](https://github.com/firefly-cpp))
- Update docs [\#335](https://github.com/NiaOrg/NiaPy/pull/335) ([zStupan](https://github.com/zStupan))

## [2.0.0rc17](https://github.com/NiaOrg/NiaPy/tree/2.0.0rc17) (2021-06-10)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc16...2.0.0rc17)

**Closed issues:**

- Maximization doesn't work [\#328](https://github.com/NiaOrg/NiaPy/issues/328)
- Remove ThrowingTask and CountingTask [\#317](https://github.com/NiaOrg/NiaPy/issues/317)
- Tasks are missing from the documentation. [\#315](https://github.com/NiaOrg/NiaPy/issues/315)
- NiaPy fails to build with Python 3.10.0a7. [\#308](https://github.com/NiaOrg/NiaPy/issues/308)

**Merged pull requests:**

- Edit Algorithms.md [\#333](https://github.com/NiaOrg/NiaPy/pull/333) ([firefly-cpp](https://github.com/firefly-cpp))
- Rename BFOA [\#331](https://github.com/NiaOrg/NiaPy/pull/331) ([zStupan](https://github.com/zStupan))
- Fixed Maximization [\#329](https://github.com/NiaOrg/NiaPy/pull/329) ([zStupan](https://github.com/zStupan))
- Remove export directory [\#327](https://github.com/NiaOrg/NiaPy/pull/327) ([zStupan](https://github.com/zStupan))
- docs: add eltociear as a contributor [\#326](https://github.com/NiaOrg/NiaPy/pull/326) ([allcontributors[bot]](https://github.com/apps/allcontributors))
- Fix typo in jade.py [\#324](https://github.com/NiaOrg/NiaPy/pull/324) ([eltociear](https://github.com/eltociear))
- Remove ThrowingTask and CountingTask [\#323](https://github.com/NiaOrg/NiaPy/pull/323) ([zStupan](https://github.com/zStupan))
- Benchmark refactor [\#321](https://github.com/NiaOrg/NiaPy/pull/321) ([zStupan](https://github.com/zStupan))
- docs: add lukapecnik as a contributor [\#320](https://github.com/NiaOrg/NiaPy/pull/320) ([allcontributors[bot]](https://github.com/apps/allcontributors))
- docs: add zStupan as a contributor [\#319](https://github.com/NiaOrg/NiaPy/pull/319) ([allcontributors[bot]](https://github.com/apps/allcontributors))
- docs: add hrnciar as a contributor [\#318](https://github.com/NiaOrg/NiaPy/pull/318) ([allcontributors[bot]](https://github.com/apps/allcontributors))
- Fix detection of two digit Python minor version [\#316](https://github.com/NiaOrg/NiaPy/pull/316) ([hrnciar](https://github.com/hrnciar))

## [2.0.0rc16](https://github.com/NiaOrg/NiaPy/tree/2.0.0rc16) (2021-05-26)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc15...2.0.0rc16)

**Implemented enhancements:**

- Create a new release [\#310](https://github.com/NiaOrg/NiaPy/issues/310)

**Closed issues:**

- niapy import fails for Python 3.6.x [\#311](https://github.com/NiaOrg/NiaPy/issues/311)

**Merged pull requests:**

- Fixed import error. [\#312](https://github.com/NiaOrg/NiaPy/pull/312) ([zStupan](https://github.com/zStupan))

## [2.0.0rc15](https://github.com/NiaOrg/NiaPy/tree/2.0.0rc15) (2021-05-14)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc14...2.0.0rc15)

**Implemented enhancements:**

- \[JOSS\] \(Optional\) Follow PEP-8 style guide in naming methods [\#123](https://github.com/NiaOrg/NiaPy/issues/123)

**Closed issues:**

- Several TODOs in ca.py [\#306](https://github.com/NiaOrg/NiaPy/issues/306)
- limit\_repair method alters the input array [\#294](https://github.com/NiaOrg/NiaPy/issues/294)
- CuckooSearch's runIteration is incompatible with other algorithms runIteration [\#281](https://github.com/NiaOrg/NiaPy/issues/281)
- """ [\#264](https://github.com/NiaOrg/NiaPy/issues/264)

**Merged pull requests:**

- Huge refactor [\#309](https://github.com/NiaOrg/NiaPy/pull/309) ([zStupan](https://github.com/zStupan))
- corrected reference URL for basic hs algorithm [\#307](https://github.com/NiaOrg/NiaPy/pull/307) ([firefly-cpp](https://github.com/firefly-cpp))
- Switched to numpy.random.Generator for generating random numbers [\#305](https://github.com/NiaOrg/NiaPy/pull/305) ([zStupan](https://github.com/zStupan))

## [2.0.0rc14](https://github.com/NiaOrg/NiaPy/tree/2.0.0rc14) (2021-04-23)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc13...2.0.0rc14)

**Closed issues:**

- scipy dependency [\#303](https://github.com/NiaOrg/NiaPy/issues/303)
- Python 2.7 support [\#301](https://github.com/NiaOrg/NiaPy/issues/301)
- Deprecation warnings [\#297](https://github.com/NiaOrg/NiaPy/issues/297)
- Bug in Algorithm.runYield - runIteration executes nGEN - 1 times [\#293](https://github.com/NiaOrg/NiaPy/issues/293)
- User defined function [\#292](https://github.com/NiaOrg/NiaPy/issues/292)

**Merged pull requests:**

- Removed scipy dependency [\#304](https://github.com/NiaOrg/NiaPy/pull/304) ([zStupan](https://github.com/zStupan))
- Dropped Python 2 Support [\#302](https://github.com/NiaOrg/NiaPy/pull/302) ([zStupan](https://github.com/zStupan))
- Run method fix [\#300](https://github.com/NiaOrg/NiaPy/pull/300) ([zStupan](https://github.com/zStupan))
- Deprecation warnings and JADE fix [\#299](https://github.com/NiaOrg/NiaPy/pull/299) ([sisco0](https://github.com/sisco0))
- some nitpicks [\#298](https://github.com/NiaOrg/NiaPy/pull/298) ([firefly-cpp](https://github.com/firefly-cpp))
- docs: add zStupan as a contributor [\#296](https://github.com/NiaOrg/NiaPy/pull/296) ([allcontributors[bot]](https://github.com/apps/allcontributors))
- Fixed bug in Algorithm.runYield [\#295](https://github.com/NiaOrg/NiaPy/pull/295) ([zStupan](https://github.com/zStupan))
- np.float is deprecated [\#291](https://github.com/NiaOrg/NiaPy/pull/291) ([firefly-cpp](https://github.com/firefly-cpp))
- BFOA quick fix [\#290](https://github.com/NiaOrg/NiaPy/pull/290) ([zStupan](https://github.com/zStupan))

## [2.0.0rc13](https://github.com/NiaOrg/NiaPy/tree/2.0.0rc13) (2021-03-10)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc12...2.0.0rc13)

**Closed issues:**

- BFOA implementation [\#288](https://github.com/NiaOrg/NiaPy/issues/288)
- BAT [\#286](https://github.com/NiaOrg/NiaPy/issues/286)
- BAT Optimization Algorithm [\#285](https://github.com/NiaOrg/NiaPy/issues/285)
- NiaPy conda dependecy problem [\#284](https://github.com/NiaOrg/NiaPy/issues/284)
- xlwt is archived: consider dropping xlwt requirement? [\#283](https://github.com/NiaOrg/NiaPy/issues/283)
- . [\#263](https://github.com/NiaOrg/NiaPy/issues/263)

**Merged pull requests:**

- BFOA Fix [\#289](https://github.com/NiaOrg/NiaPy/pull/289) ([zStupan](https://github.com/zStupan))
- BFOA [\#287](https://github.com/NiaOrg/NiaPy/pull/287) ([zStupan](https://github.com/zStupan))

## [2.0.0rc12](https://github.com/NiaOrg/NiaPy/tree/2.0.0rc12) (2020-12-04)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc11...2.0.0rc12)

**Fixed bugs:**

- Fixing issues related to tests at infinity benchmark and NPAging DE. [\#267](https://github.com/NiaOrg/NiaPy/pull/267) ([sisco0](https://github.com/sisco0))
- Fix build description [\#261](https://github.com/NiaOrg/NiaPy/pull/261) ([GregaVrbancic](https://github.com/GregaVrbancic))

**Closed issues:**

- Fedora rpm build | two tests are failing [\#252](https://github.com/NiaOrg/NiaPy/issues/252)

**Merged pull requests:**

- Harris Hawks Optimization integration [\#280](https://github.com/NiaOrg/NiaPy/pull/280) ([sisco0](https://github.com/sisco0))
- Fixed some LaTeX formulas [\#279](https://github.com/NiaOrg/NiaPy/pull/279) ([sisco0](https://github.com/sisco0))
- Implementation of PLBA algorithm [\#278](https://github.com/NiaOrg/NiaPy/pull/278) ([firefly-cpp](https://github.com/firefly-cpp))
- several TODOs removed [\#277](https://github.com/NiaOrg/NiaPy/pull/277) ([firefly-cpp](https://github.com/firefly-cpp))
- tests for RS algorithm [\#276](https://github.com/NiaOrg/NiaPy/pull/276) ([firefly-cpp](https://github.com/firefly-cpp))
- corrections in table [\#275](https://github.com/NiaOrg/NiaPy/pull/275) ([firefly-cpp](https://github.com/firefly-cpp))
- Exception handling & Random Search implementation [\#274](https://github.com/NiaOrg/NiaPy/pull/274) ([firefly-cpp](https://github.com/firefly-cpp))
- Table of implemented algorithms added [\#273](https://github.com/NiaOrg/NiaPy/pull/273) ([firefly-cpp](https://github.com/firefly-cpp))
- removing TabuSearch - immature version [\#272](https://github.com/NiaOrg/NiaPy/pull/272) ([firefly-cpp](https://github.com/firefly-cpp))
- Update README.md [\#271](https://github.com/NiaOrg/NiaPy/pull/271) ([GregaVrbancic](https://github.com/GregaVrbancic))
- LaTeX codes [\#270](https://github.com/NiaOrg/NiaPy/pull/270) ([sisco0](https://github.com/sisco0))
- Update issue templates [\#269](https://github.com/NiaOrg/NiaPy/pull/269) ([GregaVrbancic](https://github.com/GregaVrbancic))
- docs: add sisco0 as a contributor [\#268](https://github.com/NiaOrg/NiaPy/pull/268) ([allcontributors[bot]](https://github.com/apps/allcontributors))
- reference added, small fixes [\#265](https://github.com/NiaOrg/NiaPy/pull/265) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Fixes [\#262](https://github.com/NiaOrg/NiaPy/pull/262) ([lucijabrezocnik](https://github.com/lucijabrezocnik))

## [2.0.0rc11](https://github.com/NiaOrg/NiaPy/tree/2.0.0rc11) (2020-07-19)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc10...2.0.0rc11)

**Implemented enhancements:**

- Add workflow for publish to anaconda, setup.py fixes [\#259](https://github.com/NiaOrg/NiaPy/pull/259) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Fix runner exports [\#254](https://github.com/NiaOrg/NiaPy/pull/254) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Add python 3.8 [\#250](https://github.com/NiaOrg/NiaPy/pull/250) ([GregaVrbancic](https://github.com/GregaVrbancic))

**Fixed bugs:**

- OptimizationType.MAXIMIZATION does not work with GWO [\#246](https://github.com/NiaOrg/NiaPy/issues/246)
- Possible issue with unit test [\#241](https://github.com/NiaOrg/NiaPy/issues/241)
- GWO TypeError: unsupported operand type\(s\) [\#218](https://github.com/NiaOrg/NiaPy/issues/218)
- Fix algorithm utility to work with python2 and add tests [\#239](https://github.com/NiaOrg/NiaPy/pull/239) ([GregaVrbancic](https://github.com/GregaVrbancic))

**Closed issues:**

- No module named 'NiaPy.task' [\#243](https://github.com/NiaOrg/NiaPy/issues/243)
- Example run.py not working [\#238](https://github.com/NiaOrg/NiaPy/issues/238)
- Algorithms checklist [\#188](https://github.com/NiaOrg/NiaPy/issues/188)

**Merged pull requests:**

- Update versionbump [\#260](https://github.com/NiaOrg/NiaPy/pull/260) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Documentation update [\#258](https://github.com/NiaOrg/NiaPy/pull/258) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Update Sphinx theme, update outdated stuff [\#257](https://github.com/NiaOrg/NiaPy/pull/257) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Documentation update [\#256](https://github.com/NiaOrg/NiaPy/pull/256) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- updated README file [\#255](https://github.com/NiaOrg/NiaPy/pull/255) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Installation instructions for Fedora users [\#253](https://github.com/NiaOrg/NiaPy/pull/253) ([firefly-cpp](https://github.com/firefly-cpp))
- docs: add timzatko as a contributor [\#251](https://github.com/NiaOrg/NiaPy/pull/251) ([allcontributors[bot]](https://github.com/apps/allcontributors))
- Fix GWO maximization [\#249](https://github.com/NiaOrg/NiaPy/pull/249) ([GregaVrbancic](https://github.com/GregaVrbancic))
- update getting started documentation [\#248](https://github.com/NiaOrg/NiaPy/pull/248) ([GregaVrbancic](https://github.com/GregaVrbancic))
- docs: add brett18618 as a contributor [\#242](https://github.com/NiaOrg/NiaPy/pull/242) ([allcontributors[bot]](https://github.com/apps/allcontributors))
- Fix HSABA, SABA, ABA and fixes for examples [\#240](https://github.com/NiaOrg/NiaPy/pull/240) ([kb2623](https://github.com/kb2623))

## [2.0.0rc10](https://github.com/NiaOrg/NiaPy/tree/2.0.0rc10) (2019-11-12)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc9...2.0.0rc10)

**Implemented enhancements:**

- PSO binary functionality [\#187](https://github.com/NiaOrg/NiaPy/issues/187)
- Development [\#233](https://github.com/NiaOrg/NiaPy/pull/233) ([kb2623](https://github.com/kb2623))

**Fixed bugs:**

- FSS implementation [\#186](https://github.com/NiaOrg/NiaPy/issues/186)
- FPA implementation [\#185](https://github.com/NiaOrg/NiaPy/issues/185)

## [2.0.0rc9](https://github.com/NiaOrg/NiaPy/tree/2.0.0rc9) (2019-11-11)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc8...2.0.0rc9)

**Merged pull requests:**

- Fix publish workflow [\#236](https://github.com/NiaOrg/NiaPy/pull/236) ([GregaVrbancic](https://github.com/GregaVrbancic))

## [2.0.0rc8](https://github.com/NiaOrg/NiaPy/tree/2.0.0rc8) (2019-11-11)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc7...2.0.0rc8)

**Merged pull requests:**

- Fix pypi README [\#235](https://github.com/NiaOrg/NiaPy/pull/235) ([GregaVrbancic](https://github.com/GregaVrbancic))

## [2.0.0rc7](https://github.com/NiaOrg/NiaPy/tree/2.0.0rc7) (2019-11-11)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc6...2.0.0rc7)

**Merged pull requests:**

- Fix bump2version [\#234](https://github.com/NiaOrg/NiaPy/pull/234) ([GregaVrbancic](https://github.com/GregaVrbancic))

## [2.0.0rc6](https://github.com/NiaOrg/NiaPy/tree/2.0.0rc6) (2019-11-11)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc5...2.0.0rc6)

**Closed issues:**

- Confusion with GSO [\#221](https://github.com/NiaOrg/NiaPy/issues/221)
- No module named 'NiaPy.algorithms' [\#219](https://github.com/NiaOrg/NiaPy/issues/219)
- Documentation fix [\#211](https://github.com/NiaOrg/NiaPy/issues/211)

**Merged pull requests:**

- docs: add jhmenke as a contributor [\#232](https://github.com/NiaOrg/NiaPy/pull/232) ([allcontributors[bot]](https://github.com/apps/allcontributors))
- replacing badges and mentions of appveyor and travis [\#231](https://github.com/NiaOrg/NiaPy/pull/231) ([GregaVrbancic](https://github.com/GregaVrbancic))
- cleanup old ci configurations [\#230](https://github.com/NiaOrg/NiaPy/pull/230) ([GregaVrbancic](https://github.com/GregaVrbancic))
- docs: add FlorianShepherd as a contributor [\#229](https://github.com/NiaOrg/NiaPy/pull/229) ([allcontributors[bot]](https://github.com/apps/allcontributors))
- docs: add musawakiliML as a contributor [\#228](https://github.com/NiaOrg/NiaPy/pull/228) ([allcontributors[bot]](https://github.com/apps/allcontributors))
- Automatic Release [\#226](https://github.com/NiaOrg/NiaPy/pull/226) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Fixes comments in runner.py [\#225](https://github.com/NiaOrg/NiaPy/pull/225) ([GregaVrbancic](https://github.com/GregaVrbancic))
- fix comment. replace mutation and crossover with uniform one. [\#223](https://github.com/NiaOrg/NiaPy/pull/223) ([GregaVrbancic](https://github.com/GregaVrbancic))
- fix runner nRuns issue [\#222](https://github.com/NiaOrg/NiaPy/pull/222) ([GregaVrbancic](https://github.com/GregaVrbancic))
- update run\_jde.py [\#217](https://github.com/NiaOrg/NiaPy/pull/217) ([rhododendrom](https://github.com/rhododendrom))
- Added Cat Swarm Optimization algorithm [\#216](https://github.com/NiaOrg/NiaPy/pull/216) ([mihael-mika](https://github.com/mihael-mika))
- Bea algorithm [\#214](https://github.com/NiaOrg/NiaPy/pull/214) ([RokPot](https://github.com/RokPot))

## [2.0.0rc5](https://github.com/NiaOrg/NiaPy/tree/2.0.0rc5) (2019-05-06)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc4...2.0.0rc5)

**Implemented enhancements:**

- Update Runner to accept an array of algorithm objects or strings [\#189](https://github.com/NiaOrg/NiaPy/issues/189)
- Merging logging and printing task in StoppingTask  [\#208](https://github.com/NiaOrg/NiaPy/pull/208) ([firefly-cpp](https://github.com/firefly-cpp))
- Upgrade runner [\#206](https://github.com/NiaOrg/NiaPy/pull/206) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Foa fix [\#199](https://github.com/NiaOrg/NiaPy/pull/199) ([lukapecnik](https://github.com/lukapecnik))
- New examples \(algorithm info + custom init population function\) [\#198](https://github.com/NiaOrg/NiaPy/pull/198) ([firefly-cpp](https://github.com/firefly-cpp))
- Dependencies, code style, etc. [\#196](https://github.com/NiaOrg/NiaPy/pull/196) ([GregaVrbancic](https://github.com/GregaVrbancic))

**Fixed bugs:**

- jDE runs without stopping [\#201](https://github.com/NiaOrg/NiaPy/issues/201)
- Logger [\#178](https://github.com/NiaOrg/NiaPy/issues/178)

**Closed issues:**

- Initial Update [\#200](https://github.com/NiaOrg/NiaPy/issues/200)
- Port FSS algorithm to the new style [\#167](https://github.com/NiaOrg/NiaPy/issues/167)
- Documentation improvements [\#155](https://github.com/NiaOrg/NiaPy/issues/155)

**Merged pull requests:**

- Custom init pop example fix [\#213](https://github.com/NiaOrg/NiaPy/pull/213) ([firefly-cpp](https://github.com/firefly-cpp))
- Fixed example and readme.md [\#212](https://github.com/NiaOrg/NiaPy/pull/212) ([bankojan](https://github.com/bankojan))
- minor fix in examples [\#210](https://github.com/NiaOrg/NiaPy/pull/210) ([firefly-cpp](https://github.com/firefly-cpp))
- Removing ScalingTask & MoveTask [\#209](https://github.com/NiaOrg/NiaPy/pull/209) ([firefly-cpp](https://github.com/firefly-cpp))
- MBO algorithm implementation. [\#207](https://github.com/NiaOrg/NiaPy/pull/207) ([bankojan](https://github.com/bankojan))
- FOA tree aging and limitRepair bug fix. [\#205](https://github.com/NiaOrg/NiaPy/pull/205) ([lukapecnik](https://github.com/lukapecnik))
- Fixes [\#203](https://github.com/NiaOrg/NiaPy/pull/203) ([kb2623](https://github.com/kb2623))
- BA and HBA [\#202](https://github.com/NiaOrg/NiaPy/pull/202) ([kb2623](https://github.com/kb2623))
- More modified examples [\#197](https://github.com/NiaOrg/NiaPy/pull/197) ([firefly-cpp](https://github.com/firefly-cpp))
- Example for custom benchmark [\#195](https://github.com/NiaOrg/NiaPy/pull/195) ([firefly-cpp](https://github.com/firefly-cpp))
- Some changes in BA and HBA [\#194](https://github.com/NiaOrg/NiaPy/pull/194) ([firefly-cpp](https://github.com/firefly-cpp))
- significant commit of flower pollination algorithm [\#193](https://github.com/NiaOrg/NiaPy/pull/193) ([rhododendrom](https://github.com/rhododendrom))
- update of sigma calculation [\#192](https://github.com/NiaOrg/NiaPy/pull/192) ([rhododendrom](https://github.com/rhododendrom))
- PSO minor changes [\#191](https://github.com/NiaOrg/NiaPy/pull/191) ([firefly-cpp](https://github.com/firefly-cpp))
- Simplified examples - part 2 [\#190](https://github.com/NiaOrg/NiaPy/pull/190) ([firefly-cpp](https://github.com/firefly-cpp))
- Simplified examples [\#184](https://github.com/NiaOrg/NiaPy/pull/184) ([firefly-cpp](https://github.com/firefly-cpp))
- New features. [\#183](https://github.com/NiaOrg/NiaPy/pull/183) ([kb2623](https://github.com/kb2623))
- FOA examples added and README.md update [\#181](https://github.com/NiaOrg/NiaPy/pull/181) ([lukapecnik](https://github.com/lukapecnik))
- FOA [\#180](https://github.com/NiaOrg/NiaPy/pull/180) ([lukapecnik](https://github.com/lukapecnik))
- add scandir dev dependency [\#176](https://github.com/NiaOrg/NiaPy/pull/176) ([GregaVrbancic](https://github.com/GregaVrbancic))
- New algorithms and port of old algorithms [\#175](https://github.com/NiaOrg/NiaPy/pull/175) ([kb2623](https://github.com/kb2623))
- fix scrutinizer python version [\#174](https://github.com/NiaOrg/NiaPy/pull/174) ([GregaVrbancic](https://github.com/GregaVrbancic))
- New tests [\#173](https://github.com/NiaOrg/NiaPy/pull/173) ([firefly-cpp](https://github.com/firefly-cpp))

## [2.0.0rc4](https://github.com/NiaOrg/NiaPy/tree/2.0.0rc4) (2018-11-30)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc3...2.0.0rc4)

## [2.0.0rc3](https://github.com/NiaOrg/NiaPy/tree/2.0.0rc3) (2018-11-30)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/1.0.2...2.0.0rc3)

**Closed issues:**

- New mechanism for stopCond and old best values [\#168](https://github.com/NiaOrg/NiaPy/issues/168)
- Coral Reefs Optimization Algorithm \(CRO\) and Anarchic society optimization \(ASO\)  [\#148](https://github.com/NiaOrg/NiaPy/issues/148)

**Merged pull requests:**

- Added iterations counter to some of the algorithms [\#171](https://github.com/NiaOrg/NiaPy/pull/171) ([kb2623](https://github.com/kb2623))
- Added fixes for stopping conditions [\#170](https://github.com/NiaOrg/NiaPy/pull/170) ([kb2623](https://github.com/kb2623))
- Added stopping conditions [\#169](https://github.com/NiaOrg/NiaPy/pull/169) ([kb2623](https://github.com/kb2623))
- Fish school search implementation in old format [\#166](https://github.com/NiaOrg/NiaPy/pull/166) ([tuahk](https://github.com/tuahk))
- update of comments: algorithm.py [\#165](https://github.com/NiaOrg/NiaPy/pull/165) ([rhododendrom](https://github.com/rhododendrom))
- New tests for MFO [\#164](https://github.com/NiaOrg/NiaPy/pull/164) ([firefly-cpp](https://github.com/firefly-cpp))
- Moth Flame Optimization [\#163](https://github.com/NiaOrg/NiaPy/pull/163) ([kivancguckiran](https://github.com/kivancguckiran))
- update conda build for version 1.0.2 [\#162](https://github.com/NiaOrg/NiaPy/pull/162) ([GregaVrbancic](https://github.com/GregaVrbancic))
- add conda recipe [\#160](https://github.com/NiaOrg/NiaPy/pull/160) ([GregaVrbancic](https://github.com/GregaVrbancic))
- update comments [\#159](https://github.com/NiaOrg/NiaPy/pull/159) ([rhododendrom](https://github.com/rhododendrom))
- Fixes [\#158](https://github.com/NiaOrg/NiaPy/pull/158) ([kb2623](https://github.com/kb2623))
- HBA - bugfix [\#157](https://github.com/NiaOrg/NiaPy/pull/157) ([kivancguckiran](https://github.com/kivancguckiran))

## [1.0.2](https://github.com/NiaOrg/NiaPy/tree/1.0.2) (2018-10-24)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2...1.0.2)

**Fixed bugs:**

- Hybrid Bat Algorithm coding mistake? [\#156](https://github.com/NiaOrg/NiaPy/issues/156)

**Merged pull requests:**

- fix Bat Algorithm [\#161](https://github.com/NiaOrg/NiaPy/pull/161) ([GregaVrbancic](https://github.com/GregaVrbancic))

## [2](https://github.com/NiaOrg/NiaPy/tree/2) (2018-08-30)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc2...2)

## [2.0.0rc2](https://github.com/NiaOrg/NiaPy/tree/2.0.0rc2) (2018-08-30)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/2.0.0rc1...2.0.0rc2)

## [2.0.0rc1](https://github.com/NiaOrg/NiaPy/tree/2.0.0rc1) (2018-08-30)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/1.0.1...2.0.0rc1)

**Fixed bugs:**

- Differential evolution implementation  [\#135](https://github.com/NiaOrg/NiaPy/issues/135)

**Closed issues:**

- New feature: Support for maximization problems [\#146](https://github.com/NiaOrg/NiaPy/issues/146)
- New algorithms [\#145](https://github.com/NiaOrg/NiaPy/issues/145)
- Counting evaluations [\#142](https://github.com/NiaOrg/NiaPy/issues/142)
- Convergence plots [\#136](https://github.com/NiaOrg/NiaPy/issues/136)

**Merged pull requests:**

- fix rtd conf [\#154](https://github.com/NiaOrg/NiaPy/pull/154) ([GregaVrbancic](https://github.com/GregaVrbancic))
- fix rtd conf [\#153](https://github.com/NiaOrg/NiaPy/pull/153) ([GregaVrbancic](https://github.com/GregaVrbancic))
- add docs dependency [\#152](https://github.com/NiaOrg/NiaPy/pull/152) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Docs build fix [\#151](https://github.com/NiaOrg/NiaPy/pull/151) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Fixes and new algorithm [\#150](https://github.com/NiaOrg/NiaPy/pull/150) ([kb2623](https://github.com/kb2623))
- New optimization algorithm and fixes for old ones [\#149](https://github.com/NiaOrg/NiaPy/pull/149) ([kb2623](https://github.com/kb2623))
- New features [\#147](https://github.com/NiaOrg/NiaPy/pull/147) ([kb2623](https://github.com/kb2623))
- Algorithm refactoring [\#144](https://github.com/NiaOrg/NiaPy/pull/144) ([kb2623](https://github.com/kb2623))
- New algorithms and benchmarks [\#143](https://github.com/NiaOrg/NiaPy/pull/143) ([kb2623](https://github.com/kb2623))
- update [\#141](https://github.com/NiaOrg/NiaPy/pull/141) ([rhododendrom](https://github.com/rhododendrom))
- Update run\_fa.py [\#140](https://github.com/NiaOrg/NiaPy/pull/140) ([rhododendrom](https://github.com/rhododendrom))
- Update run\_abc.py [\#139](https://github.com/NiaOrg/NiaPy/pull/139) ([rhododendrom](https://github.com/rhododendrom))
- fix failing build [\#138](https://github.com/NiaOrg/NiaPy/pull/138) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Fixed DE evaluations counter [\#137](https://github.com/NiaOrg/NiaPy/pull/137) ([mlaky88](https://github.com/mlaky88))
- Fix renamed PyPI package [\#134](https://github.com/NiaOrg/NiaPy/pull/134) ([jacebrowning](https://github.com/jacebrowning))
- style fix [\#133](https://github.com/NiaOrg/NiaPy/pull/133) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- style fix [\#132](https://github.com/NiaOrg/NiaPy/pull/132) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- style fix [\#131](https://github.com/NiaOrg/NiaPy/pull/131) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- citing [\#130](https://github.com/NiaOrg/NiaPy/pull/130) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Zenodo added [\#129](https://github.com/NiaOrg/NiaPy/pull/129) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- DOI added [\#128](https://github.com/NiaOrg/NiaPy/pull/128) ([lucijabrezocnik](https://github.com/lucijabrezocnik))

## [1.0.1](https://github.com/NiaOrg/NiaPy/tree/1.0.1) (2018-03-21)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/1.0.0...1.0.1)

**Closed issues:**

- \[JOSS\] Clarify target audience [\#122](https://github.com/NiaOrg/NiaPy/issues/122)
- \[JOSS\] Comment on existing libraries/frameworks [\#121](https://github.com/NiaOrg/NiaPy/issues/121)
- \[JOSS\] Better API Documentation [\#120](https://github.com/NiaOrg/NiaPy/issues/120)
- \[JOSS\] Clarify set-up requirements in README and requirements.txt [\#119](https://github.com/NiaOrg/NiaPy/issues/119)
- Testing the algorithms [\#85](https://github.com/NiaOrg/NiaPy/issues/85)
- JOSS paper [\#60](https://github.com/NiaOrg/NiaPy/issues/60)

**Merged pull requests:**

- fix [\#127](https://github.com/NiaOrg/NiaPy/pull/127) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- reference Fix [\#126](https://github.com/NiaOrg/NiaPy/pull/126) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Documentation added [\#125](https://github.com/NiaOrg/NiaPy/pull/125) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- fix for issue \#119 [\#124](https://github.com/NiaOrg/NiaPy/pull/124) ([GregaVrbancic](https://github.com/GregaVrbancic))
- dois added [\#118](https://github.com/NiaOrg/NiaPy/pull/118) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- fixes [\#117](https://github.com/NiaOrg/NiaPy/pull/117) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Fix paper title [\#116](https://github.com/NiaOrg/NiaPy/pull/116) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Fix paper [\#115](https://github.com/NiaOrg/NiaPy/pull/115) ([GregaVrbancic](https://github.com/GregaVrbancic))
- arguments: Ts-\>integer; TournamentSelection: use shuffled indices in … [\#114](https://github.com/NiaOrg/NiaPy/pull/114) ([mlaky88](https://github.com/mlaky88))

## [1.0.0](https://github.com/NiaOrg/NiaPy/tree/1.0.0) (2018-02-28)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/1.0.0rc2...1.0.0)

**Merged pull requests:**

- Runner export [\#39](https://github.com/NiaOrg/NiaPy/pull/39) ([GregaVrbancic](https://github.com/GregaVrbancic))

## [1.0.0rc2](https://github.com/NiaOrg/NiaPy/tree/1.0.0rc2) (2018-02-28)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/1.0.0rc1...1.0.0rc2)

## [1.0.0rc1](https://github.com/NiaOrg/NiaPy/tree/1.0.0rc1) (2018-02-28)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/0.1.3a2...1.0.0rc1)

**Merged pull requests:**

- fix algorithms docs [\#113](https://github.com/NiaOrg/NiaPy/pull/113) ([GregaVrbancic](https://github.com/GregaVrbancic))
- cleanup [\#112](https://github.com/NiaOrg/NiaPy/pull/112) ([GregaVrbancic](https://github.com/GregaVrbancic))
- fix README.rst [\#111](https://github.com/NiaOrg/NiaPy/pull/111) ([GregaVrbancic](https://github.com/GregaVrbancic))
- code style fixes [\#110](https://github.com/NiaOrg/NiaPy/pull/110) ([GregaVrbancic](https://github.com/GregaVrbancic))
- whitespace fix [\#109](https://github.com/NiaOrg/NiaPy/pull/109) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Pso algorithm [\#108](https://github.com/NiaOrg/NiaPy/pull/108) ([GregaVrbancic](https://github.com/GregaVrbancic))
- CS levy flight fix [\#106](https://github.com/NiaOrg/NiaPy/pull/106) ([mlaky88](https://github.com/mlaky88))
- fix cs code style [\#105](https://github.com/NiaOrg/NiaPy/pull/105) ([GregaVrbancic](https://github.com/GregaVrbancic))
- CS fix [\#103](https://github.com/NiaOrg/NiaPy/pull/103) ([mlaky88](https://github.com/mlaky88))
- Documentation [\#102](https://github.com/NiaOrg/NiaPy/pull/102) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Finishing runner [\#101](https://github.com/NiaOrg/NiaPy/pull/101) ([GregaVrbancic](https://github.com/GregaVrbancic))

## [0.1.3a2](https://github.com/NiaOrg/NiaPy/tree/0.1.3a2) (2018-02-26)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/0.1.3a1...0.1.3a2)

## [0.1.3a1](https://github.com/NiaOrg/NiaPy/tree/0.1.3a1) (2018-02-26)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/0.1.2a4...0.1.3a1)

## [0.1.2a4](https://github.com/NiaOrg/NiaPy/tree/0.1.2a4) (2018-02-26)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/0.1.2a3...0.1.2a4)

## [0.1.2a3](https://github.com/NiaOrg/NiaPy/tree/0.1.2a3) (2018-02-26)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/0.1.2a2...0.1.2a3)

## [0.1.2a2](https://github.com/NiaOrg/NiaPy/tree/0.1.2a2) (2018-02-26)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/0.1.2a1...0.1.2a2)

**Merged pull requests:**

- fix [\#100](https://github.com/NiaOrg/NiaPy/pull/100) ([lucijabrezocnik](https://github.com/lucijabrezocnik))

## [0.1.2a1](https://github.com/NiaOrg/NiaPy/tree/0.1.2a1) (2018-02-26)

[Full Changelog](https://github.com/NiaOrg/NiaPy/compare/cd5a1ff3e1c9f426fde8b40a625abc654c5434c2...0.1.2a1)

**Merged pull requests:**

- version 0.1.2a1 [\#99](https://github.com/NiaOrg/NiaPy/pull/99) ([GregaVrbancic](https://github.com/GregaVrbancic))
- ga fix [\#98](https://github.com/NiaOrg/NiaPy/pull/98) ([mlaky88](https://github.com/mlaky88))
- test fix [\#97](https://github.com/NiaOrg/NiaPy/pull/97) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- fix docs [\#96](https://github.com/NiaOrg/NiaPy/pull/96) ([GregaVrbancic](https://github.com/GregaVrbancic))
- cs and pso fix [\#95](https://github.com/NiaOrg/NiaPy/pull/95) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- add getting started guide [\#94](https://github.com/NiaOrg/NiaPy/pull/94) ([GregaVrbancic](https://github.com/GregaVrbancic))
- algorithms docs fix [\#93](https://github.com/NiaOrg/NiaPy/pull/93) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- algorithms documentation fix [\#92](https://github.com/NiaOrg/NiaPy/pull/92) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- documentation fix [\#91](https://github.com/NiaOrg/NiaPy/pull/91) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Latex [\#90](https://github.com/NiaOrg/NiaPy/pull/90) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- fixes docs building [\#89](https://github.com/NiaOrg/NiaPy/pull/89) ([GregaVrbancic](https://github.com/GregaVrbancic))
- fix code style [\#88](https://github.com/NiaOrg/NiaPy/pull/88) ([GregaVrbancic](https://github.com/GregaVrbancic))
- changes in DE & jDE [\#87](https://github.com/NiaOrg/NiaPy/pull/87) ([rhododendrom](https://github.com/rhododendrom))
- More changes in CS [\#86](https://github.com/NiaOrg/NiaPy/pull/86) ([rhododendrom](https://github.com/rhododendrom))
- Fixed some problems in CS [\#84](https://github.com/NiaOrg/NiaPy/pull/84) ([rhododendrom](https://github.com/rhododendrom))
- fix auto build docs [\#83](https://github.com/NiaOrg/NiaPy/pull/83) ([GregaVrbancic](https://github.com/GregaVrbancic))
- fix docs build [\#82](https://github.com/NiaOrg/NiaPy/pull/82) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Gen docs [\#81](https://github.com/NiaOrg/NiaPy/pull/81) ([GregaVrbancic](https://github.com/GregaVrbancic))
- fix indent [\#80](https://github.com/NiaOrg/NiaPy/pull/80) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- typo [\#79](https://github.com/NiaOrg/NiaPy/pull/79) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- new algorithms [\#78](https://github.com/NiaOrg/NiaPy/pull/78) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- NiaPy logo added [\#77](https://github.com/NiaOrg/NiaPy/pull/77) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- fix codestyle [\#76](https://github.com/NiaOrg/NiaPy/pull/76) ([GregaVrbancic](https://github.com/GregaVrbancic))
- fixing codestyle [\#75](https://github.com/NiaOrg/NiaPy/pull/75) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Fixed evals, added cuckoo search [\#74](https://github.com/NiaOrg/NiaPy/pull/74) ([mlaky88](https://github.com/mlaky88))
- Refactoring [\#73](https://github.com/NiaOrg/NiaPy/pull/73) ([GregaVrbancic](https://github.com/GregaVrbancic))
- latex documentation fixes [\#72](https://github.com/NiaOrg/NiaPy/pull/72) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- benchmark tests added [\#71](https://github.com/NiaOrg/NiaPy/pull/71) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- tests added [\#70](https://github.com/NiaOrg/NiaPy/pull/70) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Gen docs [\#69](https://github.com/NiaOrg/NiaPy/pull/69) ([GregaVrbancic](https://github.com/GregaVrbancic))
- docs descriptions [\#68](https://github.com/NiaOrg/NiaPy/pull/68) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- prepare for docs [\#67](https://github.com/NiaOrg/NiaPy/pull/67) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- fix issues [\#66](https://github.com/NiaOrg/NiaPy/pull/66) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Readthedocs configuration [\#65](https://github.com/NiaOrg/NiaPy/pull/65) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Cleanup docs and fix benchmark comments [\#64](https://github.com/NiaOrg/NiaPy/pull/64) ([GregaVrbancic](https://github.com/GregaVrbancic))
- docs generation [\#63](https://github.com/NiaOrg/NiaPy/pull/63) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Gen docs [\#62](https://github.com/NiaOrg/NiaPy/pull/62) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Generate docs [\#61](https://github.com/NiaOrg/NiaPy/pull/61) ([GregaVrbancic](https://github.com/GregaVrbancic))
- fix csendes benchmark [\#59](https://github.com/NiaOrg/NiaPy/pull/59) ([GregaVrbancic](https://github.com/GregaVrbancic))
- compatibility bugfixes [\#58](https://github.com/NiaOrg/NiaPy/pull/58) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Docs [\#57](https://github.com/NiaOrg/NiaPy/pull/57) ([GregaVrbancic](https://github.com/GregaVrbancic))
- add OS compatibillity fixes. [\#56](https://github.com/NiaOrg/NiaPy/pull/56) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Improved Docs [\#55](https://github.com/NiaOrg/NiaPy/pull/55) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Styblinski-Tang Function added [\#54](https://github.com/NiaOrg/NiaPy/pull/54) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Sum Squares added [\#53](https://github.com/NiaOrg/NiaPy/pull/53) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- decimal fixes [\#52](https://github.com/NiaOrg/NiaPy/pull/52) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Stepint function added [\#51](https://github.com/NiaOrg/NiaPy/pull/51) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Step function [\#50](https://github.com/NiaOrg/NiaPy/pull/50) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Schumer Steiglitz Function [\#49](https://github.com/NiaOrg/NiaPy/pull/49) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Salomon function [\#48](https://github.com/NiaOrg/NiaPy/pull/48) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Quintic function added [\#47](https://github.com/NiaOrg/NiaPy/pull/47) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Qing function added [\#46](https://github.com/NiaOrg/NiaPy/pull/46) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Pinter function added [\#45](https://github.com/NiaOrg/NiaPy/pull/45) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Csendes function [\#44](https://github.com/NiaOrg/NiaPy/pull/44) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Chung reynolds function [\#43](https://github.com/NiaOrg/NiaPy/pull/43) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Ridge function [\#42](https://github.com/NiaOrg/NiaPy/pull/42) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- fix latex export [\#41](https://github.com/NiaOrg/NiaPy/pull/41) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Happy cat function added [\#40](https://github.com/NiaOrg/NiaPy/pull/40) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- add comment of arguments for fpa.py [\#38](https://github.com/NiaOrg/NiaPy/pull/38) ([rhododendrom](https://github.com/rhododendrom))
- Move test [\#37](https://github.com/NiaOrg/NiaPy/pull/37) ([GregaVrbancic](https://github.com/GregaVrbancic))
- description added [\#36](https://github.com/NiaOrg/NiaPy/pull/36) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- Feature functions2 [\#35](https://github.com/NiaOrg/NiaPy/pull/35) ([lucijabrezocnik](https://github.com/lucijabrezocnik))
- add runner export to xlsx [\#34](https://github.com/NiaOrg/NiaPy/pull/34) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Runner export [\#33](https://github.com/NiaOrg/NiaPy/pull/33) ([GregaVrbancic](https://github.com/GregaVrbancic))
- Feature functions2 [\#32](https://github.com/NiaOrg/NiaPy/pull/32) ([lucijabrezocnik](https://github.com/lucijabrezocnik))



\* *This Changelog was automatically generated by [github_changelog_generator](https://github.com/github-changelog-generator/github-changelog-generator)*
