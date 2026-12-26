
AES_SIZE ?= 256
TXT_PATH ?= text.txt

.PHONY: gen enc dec verify run
.PHONY: lint format format-check typecheck fix fullcheck precommit

gen:
	python main.py gen --ENC_PATH encrypted_aes_key.bin --OPN_KEY_PATH public.pem --PRV_KEY_PATH private.pem --SIZE $(AES_SIZE)

enc:
	python main.py enc --TXT_PATH "$(TXT_PATH)" --PRV_ASYM_KEY_PATH private.pem --ENC_KEY_PATH encrypted_aes_key.bin --ENC_TXT_PATH encrypted_text.bin

dec:
	python main.py dec --ENC_TXT_PATH encrypted_text.bin --PRV_ASYM_KEY_PATH private.pem --ENC_KEY_PATH encrypted_aes_key.bin --DEC_TXT_PATH decrypted_text.txt

verify:
	python -c "from pathlib import Path; assert Path('$(TXT_PATH)').read_bytes() == Path('decrypted_text.txt').read_bytes(), 'Files differ'; print('Files are identical')"

run:
	"$(MAKE)" gen
	"$(MAKE)" enc
	"$(MAKE)" dec
	"$(MAKE)" verify

lint:
	ruff check .

format:
	ruff format .

format-check:
	ruff format --check .

typecheck:
	pyright

fix:
	ruff check . --fix
	ruff format .

fullcheck: lint format-check typecheck

precommit:
	cd .. && pre-commit install --config lab_1/.pre-commit-config.yaml --hook-type pre-commit --hook-type pre-push
