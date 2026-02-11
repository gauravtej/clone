# On-time Pickup & Delivery (Same-date Rule)

A simple Streamlit app that:
- Flags **On-time Pickup** when `Origin pick-up time` date == `Origin initial planned arrival time` date
- Flags **On-time Delivery** when `Destination actual delivery time` date == `Destination initial planned delivery time` date
- Aggregates by **Current carrier** with % on-time
- Exports CSVs and an Excel workbook (3 sheets)

## Expected Columns (exact names)
- `Shipment ID`
- `Current carrier`
- `Origin initial planned arrival time`
- `Origin pick-up time`
- `Destination initial planned delivery time`
- `Destination actual delivery time`

## Run Locally
```bash
# 1) Create & activate a virtual env (optional)
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 2) Install
pip install -r requirements.txt

# 3) Run
streamlit run app.py
