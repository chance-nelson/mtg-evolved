# mtg-evolved — common tasks. `make` for the list.
# Python side is stdlib + numpy; the engine side needs a JDK (see README).

PY ?= python3
DB ?= runs/c2.db
PORT ?= 8090
TOKEN ?= devtoken

.PHONY: help test test-ga test-distributed serve client-dry link-data graph docker-build docker-up analyze clean

help:
	@echo "test             run every test suite (GA driver + distributed)"
	@echo "test-ga          GA driver + tracking DB tests"
	@echo "test-distributed C2 core/server/client/admin tests"
	@echo "serve            run the C2 server locally (DB=$(DB), port=$(PORT))"
	@echo "client-dry       run a fake-engine client against the local server"
	@echo "link-data        symlink the large data assets in (scripts/link-data.sh)"
	@echo "graph THRESH=0.9 rebuild the similarity-graph edge list"
	@echo "docker-build     build the C2 server image"
	@echo "docker-up        start the Docker stack (needs distributed/docker/.env)"
	@echo "analyze DB=...   strategy-comparison report from a C2 database"
	@echo "clean            remove __pycache__ directories"

test: test-ga test-distributed

test-ga:
	cd tools && $(PY) -m unittest test_deck_ga test_deck_ga_db -v

test-distributed:
	cd tools/distributed && $(PY) -m unittest test_distributed -v

serve:
	$(PY) tools/distributed/c2_server.py --db $(DB) --data-dir runs \
	    --host 127.0.0.1 --port $(PORT) --token $(TOKEN)

client-dry:
	$(PY) tools/distributed/client.py --c2-url http://127.0.0.1:$(PORT) \
	    --token $(TOKEN) --client-id dry-1 --capacity 4 --dry-run \
	    --work-dir runs/client-dry

link-data:
	bash scripts/link-data.sh

graph:
	mkdir -p edgelists
	$(PY) build_edgelist.py --dir ./vectors --metric euclidean \
	    --threshold $(THRESH) --output edgelists/edgelist_$(THRESH).csv

docker-build:
	docker build -f distributed/docker/Dockerfile.c2 -t mtg-c2 .

docker-up:
	cd distributed/docker && docker compose up --build -d

analyze:
	$(PY) tools/analyze_comparison.py --db $(DB)

clean:
	find . -name __pycache__ -type d -not -path "./.git/*" -exec rm -rf {} + 2>/dev/null || true