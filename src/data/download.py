import requests
from pathlib import Path
import zipfile


def download_dataset(data_zip_path, dataset_url):

    Path(data_zip_path).parent.mkdir(parents=True, exist_ok=True)

    response = requests.get(dataset_url, stream=True)
    response.raise_for_status()

    with open(data_zip_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)

    print(f"Downloaded dataset to {data_zip_path}")


def unzip_dataset(data_folder, zip_path):

    with zipfile.ZipFile(zip_path, 'r') as zip_file:
        zip_file.extractall(data_folder)

    print(f"Unzipped the file in {data_folder}")