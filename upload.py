import numpy as np
import pandas as pd
import json
import joblib
import warnings
import re
from pathlib import Path
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

def parse_precursor_mz(val_str: str) -> float:
    val_str = val_str.strip()
    if '/' in val_str:
        parts = val_str.split('/')
        try:
            return float(parts[0]) / float(parts[1])
        except:
            try:
                return float(parts[0])
            except:
                try:
                    return float(parts[1])
                except:
                    raise ValueError(f"Cannot convert PrecursorMZ: {val_str}")
    try:
        return float(val_str)
    except:
        raise ValueError(f"Cannot convert PrecursorMZ: {val_str}")

def parse_msp_file(msp_path: str):
    with open(msp_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    i, n_lines = 0, len(lines)
    precursor_mz, peaks, inchikey, exact_mass, ce_values, ion_mode, name = None, [], None, None, [], None, None
    while i < n_lines:
        line = lines[i].strip()
        if line.startswith('Name:'):
            name = line.split(':', 1)[1].strip()
            i += 1
            continue
        if ':' in line and not line.startswith('Name:'):
            key, val = line.split(':', 1)
            key, val = key.strip(), val.strip()
            if key == 'PrecursorMZ':
                try:
                    precursor_mz = parse_precursor_mz(val)
                except ValueError:
                    precursor_mz = None
            elif key == 'InChI':
                try:
                    from rdkit.Chem import inchi
                    inchikey = inchi.InchiToInchiKey(val)
                except:
                    pass
            elif key == 'ExactMass':
                try:
                    exact_mass = float(val)
                except:
                    pass
            elif key == 'Collision_energy':
                nums = re.findall(r'[\d.]+', val)
                if nums:
                    ce_values = [float(x) for x in nums]
            elif key == 'Ion_mode':
                ion_mode = val.strip().upper()
            i += 1
        else:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    mz, intensity = float(parts[0]), float(parts[1])
                    peaks.append((mz, intensity))
                except:
                    pass
            i += 1
    return {
        'name': name,
        'precursor_mz': precursor_mz,
        'peaks': peaks,
        'inchikey': inchikey,
        'exact_mass': exact_mass,
        'ce_values': ce_values,
        'ion_mode': ion_mode
    }

class GraphStatFeatureExtractor:
    def __init__(self, k_neighbors=2, top_k_intensity=3):
        self.k_neighbors = k_neighbors
        self.top_k_intensity = top_k_intensity
        self.feature_names = self._generate_feature_names()

    def _generate_feature_names(self):
        peak_names = ['BP', 'BPP', 'MaxM', 'MaxMP', 'MinM', 'PN', 'MM', 'MSD',
                      'ID', 'ISD', 'IM', 'MassDensity', 'PPMD', 'AvgPPMD']
        node_feat_names = ['node_mz', 'node_deltaM', 'node_normInt', 'node_logNormInt',
                           'node_zscore', 'node_posEnc', 'node_rankNorm', 'node_relMz']
        node_agg_names = [f'{n}_mean' for n in node_feat_names] + [f'{n}_std' for n in node_feat_names]
        edge_feat_names = ['edge_massDiff', 'edge_logRatio', 'edge_direction', 'edge_avgIntNorm', 'edge_selfLoop']
        edge_agg_names = [f'{n}_mean' for n in edge_feat_names] + [f'{n}_std' for n in edge_feat_names]
        global_names = ['minDeltaM_toPrecursor', 'closestIntensity', 'precursorMZ']
        test_names = ['CE_mean', 'IonMode_enc']
        return peak_names + node_agg_names + edge_agg_names + global_names + test_names

    def extract(self, mz_list, intensity_list, precursor_mz, exact_mass, ce_values, ion_mode):
        mz = np.array(mz_list, dtype=np.float64)
        intensity = np.array(intensity_list, dtype=np.float64)
        n_peaks = len(mz)
        if precursor_mz is None:
            precursor_mz = exact_mass if exact_mass is not None else 0.0
        if exact_mass is None:
            exact_mass = 0.0
        if n_peaks == 0:
            return np.zeros(self._get_feature_dim())
        peak_stats = self._compute_peak_stats(mz, intensity, exact_mass, precursor_mz)
        node_agg = self._compute_node_features(mz, intensity, precursor_mz)
        edge_agg = self._compute_edge_features(mz, intensity, precursor_mz)
        global_feats = self._compute_global_stats(mz, intensity, precursor_mz)
        test_feats = self._compute_test_features(ce_values, ion_mode)
        return np.concatenate([peak_stats, node_agg, edge_agg, global_feats, test_feats])

    def _get_feature_dim(self):
        return 14 + 16 + 10 + 3 + 2

    def _compute_peak_stats(self, mz, intensity, exact_mass, precursor_mz):
        n = len(mz)
        if n == 0:
            return np.zeros(14)
        max_int_idx = np.argmax(intensity)
        bp = mz[max_int_idx]
        bpp = abs(bp - exact_mass)
        max_m, min_m = np.max(mz), np.min(mz)
        if n > 1:
            sorted_mz = np.sort(mz)
            idx = np.searchsorted(sorted_mz, max_m)
            candidates = []
            if idx > 0:
                candidates.append(abs(max_m - sorted_mz[idx-1]))
            if idx < n-1:
                candidates.append(abs(max_m - sorted_mz[idx+1]))
            maxmp = min(candidates) if candidates else 0.0
        else:
            maxmp = 0.0
        pn = n
        mm, msd = np.mean(mz), np.std(mz, ddof=1) if n > 1 else 0.0
        im, isd = np.mean(intensity), np.std(intensity, ddof=1) if n > 1 else 0.0
        max_int = np.max(intensity)
        id_val = max_int / pn
        mass_density = max_m / pn
        if n >= 2:
            diffs = [abs(mz[i] - mz[j]) for i in range(n) for j in range(i+1, n)]
            if diffs:
                from collections import Counter
                counter = Counter(diffs)
                max_freq = max(counter.values())
                modes = [d for d, f in counter.items() if f == max_freq]
                ppmd = min(modes) if modes else 0.0
                avg_ppmd = np.mean(diffs)
            else:
                ppmd, avg_ppmd = 0.0, 0.0
        else:
            ppmd, avg_ppmd = 0.0, 0.0
        return np.array([bp, bpp, max_m, maxmp, min_m, pn, mm, msd, id_val, isd, im, mass_density, ppmd, avg_ppmd])

    def _compute_node_features(self, mz, intensity, precursor_mz):
        n = len(mz)
        if n == 0:
            return np.zeros(16)
        max_int, mean_int = np.max(intensity), np.mean(intensity)
        std_int = np.std(intensity, ddof=1) if n > 1 else 0.0
        min_m, max_m = np.min(mz), np.max(mz)
        range_m = max_m - min_m
        sorted_indices = np.argsort(mz)
        mz_sorted = mz[sorted_indices]
        rank_indices = np.argsort(-intensity)
        rank = np.zeros(n)
        rank[rank_indices] = np.arange(1, n+1)
        node_feats = []
        for i in range(n):
            mz_i = mz[i]
            delta_m = precursor_mz - mz_i
            norm_int = intensity[i] / max_int if max_int > 0 else 0.0
            log_norm = np.log(norm_int + 1e-9)
            zscore = (intensity[i] - mean_int) / std_int if std_int > 0 else 0.0
            pos = np.where(mz_sorted == mz_i)[0]
            pos_enc = pos[0] / (n - 1) if n > 1 else 0.0
            rank_norm = (rank[i] - 1) / (n - 1) if n > 1 else 0.0
            rel_mz = (mz_i - min_m) / range_m if range_m > 0 else 0.0
            node_feats.append([mz_i, delta_m, norm_int, log_norm, zscore, pos_enc, rank_norm, rel_mz])
        node_feats = np.array(node_feats)
        mean_vals = np.mean(node_feats, axis=0)
        std_vals = np.std(node_feats, axis=0, ddof=1) if n > 1 else np.zeros(8)
        return np.concatenate([mean_vals, std_vals])

    def _compute_edge_features(self, mz, intensity, precursor_mz):
        n = len(mz)
        if n < 2:
            return np.zeros(10)
        edges = set()
        for i in range(n):
            dists = [(abs(mz[i]-mz[j]), j) for j in range(n) if i != j]
            dists.sort(key=lambda x: x[0])
            for _, j in dists[:self.k_neighbors]:
                edges.add((i, j) if i < j else (j, i))
        top_indices = np.argsort(-intensity)[:self.top_k_intensity]
        for idx1 in range(len(top_indices)):
            for idx2 in range(idx1+1, len(top_indices)):
                i, j = top_indices[idx1], top_indices[idx2]
                edges.add((i, j) if i < j else (j, i))
        if precursor_mz is not None and n > 1:
            closest_idx = np.argmin(np.abs(mz - precursor_mz))
            for j in range(n):
                if j == closest_idx:
                    continue
                i = closest_idx
                edges.add((i, j) if i < j else (j, i))
        if not edges:
            return np.zeros(10)
        max_m, min_m = np.max(mz), np.min(mz)
        range_m = max_m - min_m
        max_int = np.max(intensity)
        edge_feat_list = []
        for i, j in edges:
            mass_diff = abs(mz[i] - mz[j]) / range_m if range_m > 0 else 0.0
            log_ratio = np.log(intensity[i] / intensity[j]) if intensity[j] > 0 else 0.0
            direction = 1 if mz[i] < mz[j] else 0
            avg_int_norm = ((intensity[i] + intensity[j]) / 2.0) / max_int if max_int > 0 else 0.0
            self_loop = 0.0
            edge_feat_list.append([mass_diff, log_ratio, direction, avg_int_norm, self_loop])
        edge_feats = np.array(edge_feat_list)
        mean_vals = np.mean(edge_feats, axis=0)
        std_vals = np.std(edge_feats, axis=0, ddof=1) if len(edge_feats) > 1 else np.zeros(5)
        return np.concatenate([mean_vals, std_vals])

    def _compute_global_stats(self, mz, intensity, precursor_mz):
        if len(mz) == 0 or precursor_mz is None:
            return np.array([0.0, 0.0, 0.0])
        diffs = np.abs(mz - precursor_mz)
        min_diff = np.min(diffs)
        closest_idx = np.argmin(diffs)
        closest_intensity = intensity[closest_idx]
        return np.array([min_diff, closest_intensity, precursor_mz])

    def _compute_test_features(self, ce_values, ion_mode):
        ce_mean = np.mean(ce_values) if ce_values else 0.0
        ion_enc = 0 if ion_mode and ion_mode.startswith('NEG') else 1 if ion_mode and ion_mode.startswith('POS') else 0
        return np.array([ce_mean, ion_enc])


class ExternalValidator:
    def __init__(self):
        self.output_dir = None
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.model_name = None
        self.extractor = GraphStatFeatureExtractor(k_neighbors=2, top_k_intensity=3)
        self.msp_cache = {}  

    def setup(self):
        print("\nPlease enter data paths:")
        msp_dir = input("MSP folder path: ").strip()
        csv_path = input("Physicochemical properties CSV file path: ").strip()
        output_dir = input("Output directory (default: results/external_validation): ").strip()
        if not output_dir:
            output_dir = "results/external_validation"
        self.msp_dir = Path(msp_dir)
        self.csv_path = Path(csv_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        model_dir = Path("results/retrained_regression/catboost")
        model_file = model_dir / "best_model.pkl"
        scaler_file = model_dir / "scaler.pkl"

        if not model_file.exists():
            raise FileNotFoundError(f"Model file not found: {model_file}")
        print(f"Loading model: {model_file}")
        self.model = joblib.load(model_file)
        self.model_name = "catboost"

        if scaler_file.exists():
            self.scaler = joblib.load(scaler_file)
            print(f"Loaded scaler: {scaler_file}")
        else:
            print("No scaler used")

    def load_csv_data(self):
        """Load CSV, keep all rows (no deduplication by index)."""
        print(f"Loading CSV: {self.csv_path}")
        df = pd.read_csv(self.csv_path)
        # Check required columns
        required_cols = ['number', 'category', 'SSA', 'C%', 'H/C', 'O/C', 'average_size', 'logkd']
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            print(f"Warning: CSV missing columns: {missing}")
            if 'number' not in df.columns and 'id' in df.columns:
                df.rename(columns={'id': 'number'}, inplace=True)
            if 'logkd' not in df.columns and 'Logkd' in df.columns:
                df.rename(columns={'Logkd': 'logkd'}, inplace=True)
            if 'category' not in df.columns and 'Category' in df.columns:
                df.rename(columns={'Category': 'category'}, inplace=True)

        df['logkd'] = pd.to_numeric(df['logkd'], errors='coerce')
        null_logkd = df['logkd'].isna().sum()
        if null_logkd > 0:
            print(f"logkd column has {null_logkd} invalid values (e.g., '/'), they will be marked as NaN (prediction still performed)")

        self.has_precursor_mz = 'precursor_mz' in df.columns
        if self.has_precursor_mz:
            df['precursor_mz'] = pd.to_numeric(df['precursor_mz'], errors='coerce')
            missing_mz = df['precursor_mz'].isna().sum()
            if missing_mz > 0:
                print(f"CSV precursor_mz missing {missing_mz} entries, will parse from MSP")
        else:
            print("CSV does not contain 'precursor_mz' column, will parse from MSP")

        for col in ['SSA', 'C%', 'H/C', 'O/C', 'average_size']:
            if col in df.columns:
                null_count = df[col].isna().sum()
                if null_count > 0:
                    median_val = df[col].median()
                    df[col] = df[col].fillna(median_val)
                    print(f"Physicochemical column {col} filled {null_count} missing values (median: {median_val:.4f})")
        self.df_meta = df
        cat_counts = df['category'].value_counts()
        return df

    def scan_msp_files(self):
        print(f"Scanning MSP folder: {self.msp_dir}")
        msp_files = {}
        for ext in ['*.msp', '*.MSP']:
            for f in self.msp_dir.glob(ext):
                match = re.search(r'(\d+)', f.stem)
                if match:
                    seq = int(match.group(1))
                    msp_files[seq] = f
                    print(f"Found MSP file: index {seq} -> {f.name}")
                else:
                    print(f"Warning: filename {f.name} does not contain a numeric index, skipping")
        print(f"Found {len(msp_files)} MSP files (indices: {sorted(msp_files.keys())})")
        return msp_files

    def get_msp_data(self, seq, msp_files):
        if seq in self.msp_cache:
            return self.msp_cache[seq]
        if seq not in msp_files:
            print(f"Warning: index {seq} has no corresponding MSP file")
            return None
        msp_path = msp_files[seq]
        try:
            msp_data = parse_msp_file(str(msp_path))
            self.msp_cache[seq] = msp_data
            print(f"Parsed and cached MSP file: index {seq}, peaks {len(msp_data['peaks'])}")
            return msp_data
        except Exception as e:
            print(f"Error: Failed to parse MSP file (index {seq}): {e}")
            return None

    def build_features_for_sample(self, msp_data, phys_props, csv_precursor_mz=None):
        if csv_precursor_mz is not None and not pd.isna(csv_precursor_mz):
            precursor_mz = float(csv_precursor_mz)
            mz_source = "CSV"
        else:
            precursor_mz = msp_data.get('precursor_mz')
            if precursor_mz is None:
                precursor_mz = msp_data.get('exact_mass')
                mz_source = "MSP exact_mass" if precursor_mz is not None else "None"
            else:
                mz_source = "MSP precursor_mz"
        ms_feat = self.extractor.extract(
            [p[0] for p in msp_data['peaks']],
            [p[1] for p in msp_data['peaks']],
            precursor_mz,
            msp_data.get('exact_mass'),
            msp_data.get('ce_values', []),
            msp_data.get('ion_mode')
        )
        phys_feat = np.array([
            phys_props['SSA'], phys_props['C%'], phys_props['H/C'],
            phys_props['O/C'], phys_props['average_size']
        ], dtype=np.float32)
        full_feat = np.concatenate([ms_feat, phys_feat])
        return full_feat, precursor_mz, mz_source

    def predict_sample(self, features):
        if self.scaler is not None:
            features = self.scaler.transform(features.reshape(1, -1))
        else:
            features = features.reshape(1, -1)
        if hasattr(self.model, 'predict'):
            pred = self.model.predict(features)
        else:
            pred = self.model(features)  
        pred_val = float(np.ravel(pred)[0])
        return pred_val

    def run_validation(self):
        self.setup()
        df_meta = self.load_csv_data()
        msp_files = self.scan_msp_files()
        results = []
        total_rows = len(df_meta)
        processed, skipped = 0, 0
        for idx, row in df_meta.iterrows():
            seq = int(row['number'])
            row_num = idx + 1
            print(f"Processing row {row_num}/{total_rows} (index {seq}, category {row['category']})")

            msp_data = self.get_msp_data(seq, msp_files)
            if msp_data is None:
                print(f"Warning: index {seq} no MSP data available, skipping row")
                skipped += 1
                continue
            if not msp_data['peaks']:
                print(f"Warning: index {seq} has no peaks, skipping")
                skipped += 1
                continue

            phys_props = {k: row[k] for k in ['SSA', 'C%', 'H/C', 'O/C', 'average_size']}
            csv_precursor_mz = row.get('precursor_mz', None)
            if pd.isna(csv_precursor_mz):
                csv_precursor_mz = None
            try:
                features, used_precursor_mz, mz_source = self.build_features_for_sample(
                    msp_data, phys_props, csv_precursor_mz)
            except Exception as e:
                print(f"Error: feature extraction failed (row {row_num}): {e}")
                skipped += 1
                continue
            try:
                pred = self.predict_sample(features)
            except Exception as e:
                print(f"Error: prediction failed (row {row_num}): {e}")
                skipped += 1
                continue

            logkd_true = row['logkd'] 
            if pd.isna(logkd_true):
                print(f"Row {row_num} prediction: {pred:.4f}, true value: missing (NaN)")
            else:
                print(f"Row {row_num} prediction: {pred:.4f}, true value: {logkd_true:.4f}")

            results.append({
                'number': seq,
                'category': row['category'],
                'real kd': logkd_true,
                'predicted kd': pred,
                'precursor_mz_used': used_precursor_mz,
                'precursor_mz_csv': csv_precursor_mz,
                'precursor_mz_msp': msp_data['precursor_mz'],
                'peaks_count': len(msp_data['peaks']),
                'SSA': row['SSA'],
                'C%': row['C%'],
                'H/C': row['H/C'],
                'O/C': row['O/C'],
                'average_size': row['average_size'],
                'msp_file': msp_files[seq].name if seq in msp_files else None
            })
            processed += 1
            if processed % 5 == 0:
                print(f"Processed {processed}/{total_rows} rows")
        print(f"Processing complete: successful {processed}, skipped {skipped}")
        df_results = pd.DataFrame(results)
        if df_results.empty:
            print("Error: no successfully predicted samples")
            return

        results_csv = self.output_dir / 'predictions.csv'
        df_results.to_csv(results_csv, index=False)
        print(f"Predictions saved to: {results_csv}")

def main():
    validator = ExternalValidator()
    validator.run_validation()

if __name__ == "__main__":
    main()