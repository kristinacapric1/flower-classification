# Flower Classification (PyTorch)

Rebuilt starter project. Target: five classes from TensorFlow Flower Photos:
daisy, dandelion, roses, sunflowers, tulips.

## Important
The previous run stopped during dataset download because Python's `urllib` tried to
load a malformed certificate from the Windows certificate store:
`ssl.SSLError: [ASN1] nested asn1 error (_ssl.c:4047)`.
The old `SSL_CERT_FILE` setting did not help because `urllib` still initialized
the Windows default certificate context. This version downloads with `requests`
and explicitly uses the CA bundle supplied by `certifi`; certificate verification
remains enabled.

## Windows PowerShell
```powershell
cd "$HOME\Desktop"
Expand-Archive .\Flower_Classification_Project.zip -DestinationPath . -Force
cd .\Flower_Classification_Project

py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python scripts\download_data.py
python scripts\audit_data.py
```

Do not run the old `urllib.request.urlretrieve` downloader. Do not disable SSL
verification and do not edit the Windows certificate store as a workaround.

## Expected layout
- `data/raw/flower_photos/` downloaded dataset
- `artifacts/data_audit/` audit CSV and JSON reports
- `src/flower_classifier/` reusable project modules
- `scripts/` command-line entry points
- `tests/` basic integrity tests

This starter archive restores the project foundation and fixes the known download
failure. The complete six-configuration / five-fold training pipeline must be
reconstructed and validated against the original scripts/results before treating
new runs as final experimental evidence.
