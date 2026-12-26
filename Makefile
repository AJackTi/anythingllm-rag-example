PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest

.PHONY: setup lock test demo-offline up down logs ping auth workspaces

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install --require-hashes -r requirements.lock
	.venv/bin/pip install --no-deps -e .

# Refresh requirements.lock after changing dependencies in pyproject.toml (needs uv)
lock:
	uv pip compile pyproject.toml --extra dev --universal --python-version 3.11 --generate-hashes --upgrade -o requirements.lock

test:
	$(PYTEST) -v

demo-offline:
	$(PYTHON) -m anythingllm_rag demo-offline

up:
	mkdir -p storage
	[ -f storage/.env ] || touch storage/.env
	@# AnythingLLM saves provider API keys in storage/.env, so only its owner may read it.
	@# The image runs as UID 1000. On Linux, bind mounts keep host ownership, so hand storage to it.
	@if [ "$$(uname -s)" = "Linux" ]; then \
		docker compose run --rm --no-deps --user 0:0 --entrypoint sh anythingllm -c \
			"chown -R 1000:1000 /app/server/storage /app/server/.env && chmod 600 /app/server/.env"; \
	else \
		chmod 600 storage/.env; \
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
