MS2Kd Predictor v1.2.0
======================

Purpose
-------
MS2Kd Predictor is a single-spectrum desktop application for estimating the
adsorption coefficient (Kd) of a compound on microplastics directly from an
MS/MS spectrum. No SMILES, InChI, or confirmed chemical structure is required.

How to Use
----------
1. Double-click MS2Kd.exe.
2. Click "Select .msp" and choose an MSP file.
   If the file contains multiple spectra, select the target record from the
   "Spectrum record" list.
3. Select the microplastic type: PE, PP, PS, PVC, PET, or PA.
4. Enter the average particle size in micrometres (µm).
5. Click "Predict".
6. The result panel displays:
   - log10Kd
   - Kd (L/kg)
7. Click "Export Result" to save the prediction as a CSV file.

Automatic Inputs
----------------
Only the microplastic type and average particle size need to be entered.
The remaining microplastic descriptors required by the prediction model are
applied automatically by the program.

MSP Requirements
----------------
- A precursor m/z, ion mode, and fragment peaks are recommended.
- ExactMass is used when PrecursorMZ is unavailable.
- A missing collision energy is set to zero and reported as a warning.
- A missing ion mode is handled with a warning.
- MSP field names are case-insensitive.
- Multiple spectra in one MSP file are supported.

Output
------
The model predicts log10Kd. The program calculates:

    Kd = 10 ^ log10Kd

Kd is reported in L/kg.



