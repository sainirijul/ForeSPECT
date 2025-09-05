import pathlib
import zipfile
from datetime import datetime
from distutils.util import strtobool

import pandas as pd
import requests


class TSFHandler:
    def __init__(
        self, data_dir: str = "src/forespect/validation/case_studies/raw_data"
    ):
        self.data_dir = pathlib.Path(data_dir).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def fetch_zenodo_tsf(self, record_id: int) -> pathlib.Path:
        """Download the TSF (or extract from ZIP) for a Zenodo record"""
        api = f"https://zenodo.org/api/records/{record_id}"
        meta = requests.get(api, timeout=60).json()
        files = meta["files"]

        tsf_file = None
        zip_file = None
        for f in files:
            if f["key"].lower().endswith(".tsf"):
                tsf_file = f
                break
            elif f["key"].lower().endswith(".zip"):
                zip_file = f

        if tsf_file:
            return self._download_file(tsf_file["links"]["self"], tsf_file["key"])

        # ZIP download and extract
        elif zip_file:
            zip_path = self._download_file(zip_file["links"]["self"], zip_file["key"])
            tsf_out = self._extract_tsf_from_zip(zip_path)
            zip_path.unlink()  # Delete ZIP after extraction
            print(f"Deleted ZIP file: {zip_path.name}")
            return tsf_out

        else:
            raise RuntimeError("No .tsf or .zip found for this record.")

    def _download_file(self, url: str, filename: str) -> pathlib.Path:
        out = self.data_dir / pathlib.Path(filename).name
        if not out.exists():
            print(f"Downloading {filename} ...")
            r = requests.get(url, stream=True, timeout=120)
            r.raise_for_status()
            with open(out, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
        return out

    def _extract_tsf_from_zip(self, zip_path: pathlib.Path) -> pathlib.Path:
        with zipfile.ZipFile(zip_path) as z:
            tsfs = [n for n in z.namelist() if n.lower().endswith(".tsf")]
            if not tsfs:
                raise RuntimeError("ZIP did not contain a .tsf")
            tsf_name = tsfs[0]
            tsf_out = self.data_dir / pathlib.Path(tsf_name).name
            if not tsf_out.exists():
                with z.open(tsf_name) as zf, open(tsf_out, "wb") as fh:
                    fh.write(zf.read())
        return tsf_out

    def convert_tsf_to_dataframe(
        self,
        tsf_path: str,
        replace_missing_vals_with="NaN",
        value_column_name="series_value",
    ) -> dict:
        col_names, col_types = [], []
        all_data, all_series = {}, []

        dataset_name = None
        dataset_description = []
        frequency = None
        forecast_horizon = None
        contain_missing_values = None
        contain_equal_length = None
        found_data_tag = False
        dataset_source = None
        reading_description = False
        capture_source_next = False

        with open(tsf_path, "r", encoding="cp1252") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue

                # Description section
                if line.startswith("# Dataset Information"):
                    reading_description = True
                    continue

                if reading_description:
                    if line.startswith("#") and line.strip() == "#":
                        continue
                    if capture_source_next and line.startswith("#"):
                        dataset_source = line.lstrip("# ").strip()
                        capture_source_next = False
                        reading_description = False
                        continue
                    if "# For more details, please refer to" in line:
                        capture_source_next = True
                        continue
                    if line.startswith("#"):
                        dataset_description.append(line.lstrip("# ").strip())
                    continue

                # Metadata section
                if line.startswith("@"):
                    if line.strip().lower() == "@data":
                        if not col_names:
                            raise ValueError("Missing @attribute section.")
                        found_data_tag = True
                    else:
                        rel, freq, horizon, missing = self._parse_metadata_line(
                            line, col_names, col_types
                        )
                        if rel:
                            dataset_name = rel
                        if freq:
                            frequency = freq
                        if horizon:
                            forecast_horizon = horizon
                        if missing is not None:
                            if line.startswith("@missing"):
                                contain_missing_values = missing
                            else:
                                contain_equal_length = missing

                # Data section
                elif not line.startswith("#"):
                    if not found_data_tag:
                        raise ValueError("Missing @data tag before series.")
                    if not all_data:
                        for col in col_names:
                            all_data[col] = []

                    attributes, numeric_series = self._parse_series_line(
                        line, col_names, col_types, replace_missing_vals_with
                    )
                    all_series.append(pd.Series(numeric_series).array)
                    for col, val in zip(col_names, attributes):
                        all_data[col].append(val)

        all_data[value_column_name] = all_series
        loaded_data = pd.DataFrame(all_data)

        # Determine series type
        num_series = len(all_series)
        lengths = [len(s) for s in all_series]
        series_type = (
            "UNIVARIATE" if num_series == 1 or len(set(lengths)) > 1 else "MULTIVARIATE"
        )

        if forecast_horizon is None:
            forecast_horizon = 1

        return {
            "data": loaded_data,
            "dataset_name": dataset_name,
            "description": " ".join(dataset_description),
            "source": dataset_source,
            "frequency": frequency,
            "forecast_horizon": forecast_horizon,
            "missing_values": contain_missing_values,
            "equal_length": contain_equal_length,
            "num_series": num_series,
            "series_type": series_type,
        }

    @staticmethod
    def _parse_metadata_line(line, col_names, col_types):
        line_content = line.split(" ")

        if line.startswith("@attribute"):
            if len(line_content) != 3:
                raise ValueError("Invalid @attribute specification.")
            col_names.append(line_content[1])
            col_types.append(line_content[2])
            return None, None, None, None

        if len(line_content) != 2:
            raise ValueError("Invalid meta-data specification.")

        key, value = line_content
        if key == "@relation":
            return value, None, None, None
        elif key == "@frequency":
            return None, value, None, None
        elif key == "@horizon":
            return None, None, int(value), None
        elif key == "@missing":
            return None, None, None, bool(strtobool(value))
        elif key == "@equallength":
            return None, None, None, bool(strtobool(value))

        return None, None, None, None

    @staticmethod
    def _parse_series_line(line, col_names, col_types, replace_missing_vals_with):
        full_info = line.split(":")
        if len(full_info) != (len(col_names) + 1):
            raise ValueError("Missing attributes/values in series.")

        series_str = full_info[-1].split(",")
        if not series_str:
            raise ValueError("Empty series values.")

        numeric_series = [
            replace_missing_vals_with if val == "?" else float(val)
            for val in series_str
        ]

        if numeric_series.count(replace_missing_vals_with) == len(numeric_series):
            raise ValueError("All series values are missing.")

        attributes = []
        for i, col_type in enumerate(col_types):
            raw_val = full_info[i]
            if col_type == "numeric":
                attributes.append(int(raw_val))
            elif col_type == "string":
                attributes.append(str(raw_val))
            elif col_type == "date":
                attributes.append(datetime.strptime(raw_val, "%Y-%m-%d %H-%M-%S"))
            else:
                raise ValueError(f"Unsupported attribute type: {col_type}")

        return attributes, numeric_series


if __name__ == "__main__":
    handler = TSFHandler()

    # Experiment Datasets
    dataset_dict = {
        "Mixed Domain Type M1 Yearly": 4656193,
        "Mixed Domain Type M3 Yearly": 4656222,
        "Tourism Yearly": 4656103,
        "Solar Energy Weekly": 4656151,
        "Sanfransico Traffic Hourly": 4656132,
        "Electricity Weekly": 4656141,
        "Weather Weekly": 4654822,
        "COVID Daily": 4656009,
        "US Births Daily": 4656049,
    }
    for dataset in dataset_dict.values():
        tsf_path = handler.fetch_zenodo_tsf(dataset)

        # Parse the TSF file into DataFrame with metadata
        tsf_info = handler.convert_tsf_to_dataframe(tsf_path)

        print(tsf_info)
