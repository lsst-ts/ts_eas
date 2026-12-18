.. py:currentmodule:: lsst.ts.eas

.. _lsst.ts.eas.version_history:

###############
Version History
###############

.. towncrier release notes start

v0.18.2 (2026-12-18)
====================

Bug Fixes
---------

- Kept nighttime louver control running when EAS throttles the louvers below the dome-open threshold, and added ``minimum_position`` so that EAS never commands a louver to a position between closed and this minimum. (`SSW-3327 <https://rubinobs.atlassian.net//browse/SSW-3327>`_)


v0.18.1 (2026-11-23)
====================

Bug Fixes
---------

- Gated setLouver commands to prevent the same command from being sent twice. (`SSW-3180 <https://rubinobs.atlassian.net//browse/SSW-3180>`_)
- Gated applySetpoints and heaterFanDemand commands to prevent the same setpoints from being sent to MTM1M3TS twice. (`SSW-3204 <https://rubinobs.atlassian.net//browse/SSW-3204>`_)


v0.18.0 (2026-10-15)
====================

New Features
------------

- Added catchup for HVAC when one or more AHUs are disabled. (`OSW-1891 <https://rubinobs.atlassian.net//browse/OSW-1891>`_)
- Split louver control out of ``DomeModel`` into new ``LouverModel``, and added nighttime louver control. (`OSW-2426 <https://rubinobs.atlassian.net//browse/OSW-2426>`_)


Documentation
-------------

- Added insert-license pre-commit hook. (`OSW-2878 <https://rubinobs.atlassian.net//browse/OSW-2878>`_)


Other Changes and Additions
---------------------------

- Adopted the standard TSSW GitHub workflows, set up the towncrier version history, removed scons support, and aligned the packaging with the developer guide. (`SSW-3006 <https://rubinobs.atlassian.net//browse/SSW-3006>`_)


v0.17.2 (2026-07-01)
====================

Bug Fixes
---------

- Added one last louver command to be issued after sundown to restore to the observer-commanded positions. (`OSW-2643 <https://rubinobs.atlassian.net//browse/OSW-2643>`_)


v0.17.1 (2026-06-19)
====================

Bug Fixes
---------

- Revised daytime control louver rules. (`OSW-2455 <https://rubinobs.atlassian.net//browse/OSW-2455>`_)


v0.17.0 (2026-06-11)
====================

New Features
------------

- Added clamping around glass temperature. (`OSW-2418 <https://rubinobs.atlassian.net//browse/OSW-2418>`_)


v0.16.1 (2026-05-29)
====================

Bug Fixes
---------

- Added a temporary copy of the MTDome louver table, for backward compatibility until it is available in the ts_xml conda package. (`OSW-2358 <https://rubinobs.atlassian.net/browse/OSW-2358>`_)


v0.16.0 (2026-05-28)
====================

New Features
------------

- Added daytime control of louvers. (`OSW-1555 <https://rubinobs.atlassian.net//browse/OSW-1555>`_)
- Added a configurable setpoint cadence for nighttime closed-dome operation in HVAC and TMA. (`OSW-2265 <https://rubinobs.atlassian.net//browse/OSW-2265>`_)


Bug Fixes
---------

- Added frequency control via configFan when enabling VEC-04. (`OSW-2348 <https://rubinobs.atlassian.net//browse/OSW-2348>`_)


Other Changes and Additions
---------------------------

- Renamed ``closedatnite`` configuration items to ``closed_at_night``. (`OSW-2237 <https://rubinobs.atlassian.net//browse/OSW-2237>`_)
- Removed the unused ``glycol_forecast_active`` flag from ``HvacModel``. It was a leftover from when the weather forecast was expected to apply glycol setpoints; that behavior was later removed but the flag remained. (`OSW-2274 <https://rubinobs.atlassian.net//browse/OSW-2274>`_)


v0.15.0 (2026-05-06)
====================

New Features
------------

- Added WeatherForecast remote. (`OSW-1772 <https://rubinobs.atlassian.net//browse/OSW-1772>`_)
- Removed AHU enum fallback. (`OSW-2022 <https://rubinobs.atlassian.net//browse/OSW-2022>`_)
- Removed no-longer-used delay in dome_model in favor of DelayController. (`OSW-2054 <https://rubinobs.atlassian.net//browse/OSW-2054>`_)


Bug Fixes
---------

- Improved assurances that code will respond to dome open events. (`OSW-2054 <https://rubinobs.atlassian.net//browse/OSW-2054>`_)
- Added nighttime control of glycol chillers. (`OSW-2128 <https://rubinobs.atlassian.net//browse/OSW-2128>`_)


v0.14.0 (2026-04-01)
====================

New Features
------------

- Added M1M3 and topend closedatnite and HVAC params. (`OSW-1372 <https://rubinobs.atlassian.net//browse/OSW-1372>`_)
- Made active AHUs an EAS configuration. (`OSW-1999 <https://rubinobs.atlassian.net//browse/OSW-1999>`_)
- Updated EAS to use the renamed HVAC enumeration entries. (`OSW-2085 <https://rubinobs.atlassian.net//browse/OSW-2085>`_)


Bug Fixes
---------

- Added prevention of multiple simultaneous commands to a remote. (`OSW-1906 <https://rubinobs.atlassian.net//browse/OSW-1906>`_)
- Fixed documentation build. (`OSW-1906 <https://rubinobs.atlassian.net//browse/OSW-1906>`_)
- Re-raise CancelledError when it originates externally. (`OSW-1906 <https://rubinobs.atlassian.net//browse/OSW-1906>`_)


v0.13.0 (2026-03-02)
====================

New Features
------------

- Implemented multiple delay modes. (`OSW-1496 <https://rubinobs.atlassian.net//browse/OSW-1496>`_)


Bug Fixes
---------

- Ensured sunrise M1M3TS setpoints ignore fan-driven glycol adjustments and reset any prior tuning. (`OSW-1629 <https://rubinobs.atlassian.net//browse/OSW-1629>`_)
- Added clear of cached values when dome closes, to ensure VEC-04 operates when re-opened. (`OSW-1780 <https://rubinobs.atlassian.net//browse/OSW-1780>`_)


v0.12.0 (2026-01-20)
====================

New Features
------------

- Added in-flight changes to features_to_disable. (`OSW-1678 <https://rubinobs.atlassian.net//browse/OSW-1678>`_)


Bug Fixes
---------

- Avoid sending commands when CSC is DISABLED. (`OSW-1453 <https://rubinobs.atlassian.net//browse/OSW-1453>`_)


v0.11.0 (2026-01-06)
====================

New Features
------------

- Added command wrapper to wait for CSC ENABLED and handle errors. (`OSW-1146 <https://rubinobs.atlassian.net//browse/OSW-1146>`_)
- Switched from black to ruff. (`OSW-1558 <https://rubinobs.atlassian.net//browse/OSW-1558>`_)
- Added glycol_absolute_maximum limit. (`OSW-1558 <https://rubinobs.atlassian.net//browse/OSW-1558>`_)


v0.10.0 (2025-12-12)
===================

New Features
------------

- Added AHU setpoint delta to config. (`OSW-1067 <https://rubinobs.atlassian.net//browse/OSW-1067>`_)
- Added louvers to dome opening condition. (`OSW-1488 <https://rubinobs.atlassian.net//browse/OSW-1488>`_)


Bug Fixes
---------

- Fixed deadband logic in TMA setpoints. (`OSW-1563 <https://rubinobs.atlassian.net//browse/OSW-1563>`_)


v0.9.7 (2025-12-04)
===================

Bug Fixes
---------

- Fixed detection of dome open condition. (`OSW-1540 <https://rubinobs.atlassian.net//browse/OSW-1540>`_`)


v0.9.6 (2025-11-27)
===================

Bug Fixes
---------

- Removed non-existent 'index' attribute of Remote. (`OSW-1513 <https://rubinobs.atlassian.net//browse/OSW-1513>`_)


v0.9.5 (2025-11-21)
===================

New Features
------------

- Ensured Remote objects are constructed one time only. (`OSW-1405 <https://rubinobs.atlassian.net//browse/OSW-1405>`_)


v0.9.4 (2025-11-13)
===================

Bug Fixes
---------

- Changed control of VEC-04 to device ID 802. (`OSW-1409 <https://rubinobs.atlassian.net//browse/OSW-1409>`_)


v0.9.3 (2025-11-07)
===================

New Features
------------

- Added glycol_chillers as a features_to_disable option. (`OSW-1391 <https://rubinobs.atlassian.net//browse/OSW-1391>`_)


v0.9.2 (2025-11-04)
===================

New Features
------------

- Made fan speed parameters configurable. (`OSW-1147 <https://rubinobs.atlassian.net//browse/OSW-1147>`_)


Performance Enhancement
-----------------------

- Updated ts-conda-build dependency version and conda build string. (`OSW-1207 <https://rubinobs.atlassian.net//browse/OSW-1207>`_)


v0.9.1 (2025-09-04)
===================

Bug Fixes
---------

- Added headerPWM argument to the heaterFanDemand command. (`OSW-996 <https://rubinobs.atlassian.net//browse/OSW-996>`_)


v0.9.0 (2025-09-01)
===================

New Features
------------

- Added HVAC setpoint control for nighttime. (`OSW-656 <https://rubinobs.atlassian.net//browse/OSW-656>`_)
- Added control of the M1M3TS fans and dynamic glycol setpoint offset. (`OSW-820 <https://rubinobs.atlassian.net//browse/OSW-820>`_)
- Rely on SAL to get the previous MTM1M3TS setpoint. (`OSW-878 <https://rubinobs.atlassian.net//browse/OSW-878>`_)


Bug Fixes
---------

- Don't skip last night in searching for twilight temperature. (`OSW-878 <https://rubinobs.atlassian.net//browse/OSW-878>`_)


v0.8.6 (2025-08-12)
===================

New Features
------------

- Implemented cooling rate limit. (`OSW-752 <https://rubinobs.atlassian.net//browse/OSW-752>`_)


Bug Fixes
---------

- Fixed MTMount.setThermal to supply state argument. (`OSW-752 <https://rubinobs.atlassian.net//browse/OSW-752>`_)


v0.8.5 (2025-07-23)
===================

Bug Fixes
---------

* Corrected application of setpoint to M1M3TS when the temperature is warming.

New Features
------------

* Added lower limit for HVAC temperature.
* Added control of the top end setpoint.


v0.8.2 (2025-06-13)
===================

New Features
------------

- * Added noon and twilight timers.
  * Added control of the AHU setpoint at noon.
  * Added M1M3TS control. (`DM-50705 <https://rubinobs.atlassian.net//browse/DM-50705>`_)
- * Sets up M1M3TS to track ESS:112 when the dome is open.
  * Deadbands and heating limits added for MTM1M3TS.
  * Several parameters added to configuration. (`DM-51013 <https://rubinobs.atlassian.net//browse/DM-51013>`_)


v0.8.1 (2025-05-20)
===================

Bug Fixes
---------

- Fixed memory leak. (`DM-51001 <https://rubinobs.atlassian.net//browse/DM-51001>`_)


v0.8.0 (2025-05-16)
===================

New Features
------------

- Added control loop for the HVAC based on dome and wind state. (`DM-50351 <https://rubinobs.atlassian.net//browse/DM-50351>`_)
- Added towncrier. (`DM-50624 <https://rubinobs.atlassian.net//browse/DM-50624>`_)


API Removal or Deprecation
--------------------------

- Removed M1M3TS control loop. (`DM-50624 <https://rubinobs.atlassian.net//browse/DM-50624>`_)


v0.6.1
======

* Implemented fans and valve off on CSC disable.

v0.6.0
======

* Add Brian Stadler's script for M1M3 thermal control.

v0.5.1
======

* Update the version of ts-conda-build to 0.4 in the conda recipe.

Requires:

* ts_salobj 7.0
* ts_idl 3.1
* IDL file for EAS from ts_xml 8.0

v0.5.0
======

* Improve entry point.
* Add support for multiple Python versions for conda.
* Sort imports with isort.
* Install new pre-commit hooks.
* Add MyPy support.

Requires:

* ts_salobj 7.0
* ts_idl 3.1
* IDL file for EAS from ts_xml 8.0

v0.4.0
======

* Modernize pre-commit config versions.
* Switch to pyproject.toml.
* Use entry_points instead of bin scripts.

Requires:

* ts_salobj 7.0
* ts_idl 3.1
* IDL file for EAS from ts_xml 8.0

v0.3.0
======

Prepared for salobj 7.

Requires:

* ts_salobj 7.0
* ts_idl 3.1
* IDL file for EAS from ts_xml 8.0

v0.2.0
======

Upgraded black to version 20 and ts-conda-build to 0.3

Requires:

* ts_salobj 6.3
* ts_idl 3.1
* IDL file for EAS from ts_xml 8.0


v0.1.0
======

First release of the EAS CSC.

This version basically is an empty CSC to which functionality will be added in a later stage.

Requires:

* ts_salobj 6.3
* ts_idl 3.0
* IDL file for EAS from ts_xml 8.0
