.PHONY: all data audio train reproduce demo test clean

all: reproduce

data:
	python -m src.data_generator

audio:
	python -m src.generate_audio

train:
	python -m src.experiments.runner

reproduce:
	python reproduce.py

demo:
	streamlit run src/web/app.py --server.port 8501

test:
	pytest tests/ -v

clean:
	rm -rf __pycache__ src/__pycache__ src/*/__pycache__
