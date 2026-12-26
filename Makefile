PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest

.PHONY: setup test demo-offline up down logs ping auth workspaces

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -e ".[dev]"

test:
	$(PYTEST) -v

demo-offline:
	$(PYTHON) -m anythingllm_rag demo-offline

up:
	mkdir -p storage
	[ -f storage/.env ] || touch storage/.env
	@# The image runs as UID 1000. On Linux, bind mounts keep host ownership, so hand storage to it.
	@if [ "$$(uname -s)" = "Linux" ]; then \
		docker compose run --rm --no-deps --user 0:0 --entrypoint chown anythingllm \
			-R 1000:1000 /app/server/storage /app/server/.env; \
	fi
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f anythingllm

ping:
	$(PYTHON) -m anythingllm_rag ping

auth:
	$(PYTHON) -m anythingllm_rag auth

workspaces:
	$(PYTHON) -m anythingllm_rag workspaces
