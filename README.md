# Wolf Shelter Tracker (Streamlit)

This is a Streamlit app for visualizing a wolf track and clustering “potential shelter” points with DBSCAN.

## Run locally (Python)

### Prerequisites
- Python 3.10+ recommended

### Install & start

```bash
cd /home/slava/Public/Wolf

python3 -m venv .venv
source .venv/bin/activate

pip install -U pip
pip install -r requirements.txt

streamlit run main.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`).

## Data input

- **Upload**: use the sidebar file uploader (XLSX).
- **Default file**: if the file exists at:
  - `/home/slava/Public/UNI/Gagat 1-15 05 2025.xlsx`
  the app will load it automatically on startup. Uploading a file overrides the default.

## Run with Docker (optional)

Build:

```bash
cd /home/slava/Public/Wolf
docker build -t wolf-streamlit:latest .
```

Run:

```bash
docker run --rm -p 8501:8501 wolf-streamlit:latest
```

Open `http://localhost:8501`.

