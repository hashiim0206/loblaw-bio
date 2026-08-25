.PHONY: setup pipeline dashboard

# Install all required Python dependencies
setup:
	pip install -r requirements.txt

# Run the full data pipeline: load data, then run all analysis
pipeline:
	python load_data.py
	python analysis.py

# Start the interactive Dash dashboard
dashboard:
	python dashboard.py
