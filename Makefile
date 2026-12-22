# SPDX-License-Identifier: Apache-2.0
# Track 2: DeepSeek-V4.1-Flash-1214 Cloud TPU Trillium (v6e-8 / v6e-16 / Colab v6e-1)
# Host C++17 AVX-512/Engram Library, Isolated Network Puller (bin_net/) & 22-Standard ISO / CA-17 Gate

SHELL         := /usr/bin/env bash
ROOT          := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
CXX           ?= g++
ISO_PACK_DIR  := iso-audit-pack
ISO_REC_DIR   := $(ISO_PACK_DIR)/receipts
ISO_ART_DIR   := $(ISO_PACK_DIR)/artifacts

PREFIX_MAP    := -ffile-prefix-map=$(ROOT)=. -fmacro-prefix-map=$(ROOT)=.
ISO_CXXFLAGS  := -std=c++17 -O3 -Wall -Wextra -Werror -Wno-unused-parameter $(PREFIX_MAP) \
                 -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -Wl,--build-id=sha1 -pthread

OFFLINE_ELFS := \
	--elf bin/dsv41_sub_isa_verifier \
	--elf bin/dsv41_safetensors_param_verifier \
	--elf bin/california_statutory_verifier \
	--elf bin/iso_evidence_verifier \
	--elf bin/iso_release_gate \
	--elf bin/kolmogorov_dumitrescu_metrology_verifier \
	--elf bin/applied_ontology_kolmogorov_dumitrescu_verifier \
	--elf bin/iso_conformance_pdf \
	--elf bin/iso_svg_plates \
	--elf bin/ernie55_sanitize_session

.PHONY: all host-lib net-tools iso-tools california-audit iso-evidence clean

all: host-lib iso-tools net-tools

host-lib: build/libdsv41_host_avx512.so

build/libdsv41_host_avx512.so: src/dsv41_host_avx512_hlut4.cpp src/dsv41_engram_ddr5_gather.cpp src/dsv41_hlut4_pack.hpp
	@mkdir -p build
	$(CXX) -std=c++17 -O3 -fPIC -shared -Wall -Wextra -Werror -Wno-unused-parameter \
		$(PREFIX_MAP) -Wl,-z,relro,-z,now -Wl,-z,noexecstack -Wl,--build-id=sha1 \
		-fopenmp -Isrc src/dsv41_host_avx512_hlut4.cpp src/dsv41_engram_ddr5_gather.cpp \
		-o $@ -pthread

net-tools: bin_net/dsv41_hf_pull

bin_net/dsv41_hf_pull: tools/net/dsv41_hf_pull.cpp src/dsv41_json.hpp
	@mkdir -p bin_net
	$(CXX) $(ISO_CXXFLAGS) -Isrc tools/net/dsv41_hf_pull.cpp -o $@

bin/california_statutory_verifier: tools/california_statutory_verifier.cpp
	@mkdir -p bin
	$(CXX) $(ISO_CXXFLAGS) $< -o $@ -lz

iso-tools: bin/california_statutory_verifier
	@mkdir -p bin $(ISO_REC_DIR) $(ISO_ART_DIR)
	$(CXX) $(ISO_CXXFLAGS) -Isrc tools/dsv41_sub_isa_verifier.cpp -o bin/dsv41_sub_isa_verifier
	$(CXX) $(ISO_CXXFLAGS) -Isrc tools/dsv41_safetensors_param_verifier.cpp -o bin/dsv41_safetensors_param_verifier
	$(CXX) $(ISO_CXXFLAGS) -Isrc tools/iso_evidence_verifier.cpp -o bin/iso_evidence_verifier
	$(CXX) $(ISO_CXXFLAGS) tools/kolmogorov_dumitrescu_metrology_verifier.cpp -o bin/kolmogorov_dumitrescu_metrology_verifier
	$(CXX) $(ISO_CXXFLAGS) tools/applied_ontology_kolmogorov_dumitrescu_verifier.cpp -o bin/applied_ontology_kolmogorov_dumitrescu_verifier
	$(CXX) $(ISO_CXXFLAGS) tools/iso_conformance_pdf.cpp -o bin/iso_conformance_pdf
	$(CXX) $(ISO_CXXFLAGS) tools/iso_svg_plates.cpp -o bin/iso_svg_plates
	$(CXX) $(ISO_CXXFLAGS) tools/iso_release_gate.cpp -o bin/iso_release_gate
	$(CXX) $(ISO_CXXFLAGS) tools/ernie55_sanitize_session.cpp -o bin/ernie55_sanitize_session

california-audit: bin/california_statutory_verifier
	@mkdir -p $(ISO_REC_DIR)
	./bin/california_statutory_verifier \
		--doc $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
		--iso-receipt $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--dhf-zip $(ISO_PACK_DIR)/dhf/dsh-session-dsv41-1214-wave11-stage-e-sanitized.zip \
		--require-dhf-zip \
		--json $(ISO_REC_DIR)/california_statutory_conformity_receipt.json

iso-evidence: iso-tools host-lib
	@OVERLAY_ARG=""; \
	if [ -f "$(ISO_ART_DIR)/applied_ontology_overlay.safetensors" ]; then \
		OVERLAY_ARG="--overlay $(ISO_ART_DIR)/applied_ontology_overlay.safetensors"; \
	fi; \
	LOGITS_ARG=""; \
	if [ -f "$(ISO_ART_DIR)/stage_d_real_logits.bin" ]; then \
		LOGITS_ARG="--real-logits $(ISO_ART_DIR)/stage_d_real_logits.bin"; \
	fi; \
	./bin/dsv41_sub_isa_verifier --self-test-sub-isa $$OVERLAY_ARG $$LOGITS_ARG \
		--json $(ISO_REC_DIR)/sub_isa_invariant_receipt.json
	./bin/applied_ontology_kolmogorov_dumitrescu_verifier \
		--json $(ISO_REC_DIR)/applied_ontology_stage_d_receipt.json
	@if [ -f "$(ISO_ART_DIR)/stage_d_real_logits.bin" ]; then \
		./bin/kolmogorov_dumitrescu_metrology_verifier --self-test \
			--real-logits "$(ISO_ART_DIR)/stage_d_real_logits.bin" --require-real-logits \
			--sub-isa-receipt $(ISO_REC_DIR)/sub_isa_invariant_receipt.json \
			--max-kld 0.0005 --min-top1 0.995 \
			--json $(ISO_REC_DIR)/kolmogorov_dumitrescu_metrology_receipt.json; \
	else \
		./bin/kolmogorov_dumitrescu_metrology_verifier --self-test \
			--sub-isa-receipt $(ISO_REC_DIR)/sub_isa_invariant_receipt.json \
			--json $(ISO_REC_DIR)/kolmogorov_dumitrescu_metrology_receipt.json; \
	fi
	./bin/iso_conformance_pdf --self-test --pages 4 --verify-zero-pii \
		--out $(ISO_ART_DIR)/iso_conformance_dossier_4page.pdf
	./bin/iso_svg_plates --out-dir $(ISO_ART_DIR)
	@for svg in $(ISO_ART_DIR)/*.svg; do \
		[ -f "$$svg" ] || continue; \
		./bin/california_statutory_verifier \
			--stamp-sb942-svg "$$svg" \
			--system "bespoke-ontology-dsv41-tpu-plate" \
			--version "v1.3.0-wave11-1214-trillium-tp3-ring-224g" \
			--timestamp "2026-12-19T00:00:00Z"; \
		./bin/california_statutory_verifier --verify-sb942 "$$svg"; \
	done
	./bin/iso_evidence_verifier --self-test \
		$(OFFLINE_ELFS) \
		--hash-file $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
		--hash-file tools/california_statutory_verifier.cpp \
		--ssh-conf $(ISO_PACK_DIR)/ssh/99-pq-only.conf \
		--sbom $(ISO_REC_DIR)/cyclonedx_1_5_minimal_soup.json \
		--json $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--sha512sums $(ISO_REC_DIR)/SHA512SUMS.txt \
		--slhdsa-out $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa
	$(MAKE) california-audit
	@ALL_PACK_HASH=""; \
	for f in $$(find $(ISO_PACK_DIR) -type f \
		! -name "SHA512SUMS.txt" \
		! -name "SHA512SUMS.txt.slhdsa" \
		! -name "iso_technical_evidence_receipt.json" \
		! -name "cyclonedx_1_5_minimal_soup.json" | sort); do \
		ALL_PACK_HASH="$$ALL_PACK_HASH --hash-file $$f"; \
	done; \
	./bin/iso_evidence_verifier --self-test \
		$(OFFLINE_ELFS) \
		--hash-file tools/california_statutory_verifier.cpp \
		--hash-file tools/dsv41_sub_isa_verifier.cpp \
		$$ALL_PACK_HASH \
		--ssh-conf $(ISO_PACK_DIR)/ssh/99-pq-only.conf \
		--sbom $(ISO_REC_DIR)/cyclonedx_1_5_minimal_soup.json \
		--json $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--sha512sums $(ISO_REC_DIR)/SHA512SUMS.txt \
		--slhdsa-out $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa
	cp -a $(ISO_REC_DIR)/SHA512SUMS.txt $(ISO_PACK_DIR)/SHA512SUMS.txt
	cp -a $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa $(ISO_PACK_DIR)/SHA512SUMS.txt.slhdsa
	@UNSIGNED=0; \
	for f in $$(find $(ISO_PACK_DIR) -type f ! -name "SHA512SUMS.txt" ! -name "SHA512SUMS.txt.slhdsa" | sort); do \
		bn="$$(basename "$$f")"; \
		if ! grep -Fq "  $$bn" $(ISO_REC_DIR)/SHA512SUMS.txt; then \
			echo "[ISO-EVIDENCE] UNSIGNED: $$f"; UNSIGNED=$$((UNSIGNED + 1)); \
		fi; \
	done; \
	echo "[ISO-EVIDENCE] iso-audit-pack UNSIGNED_COUNT=$$UNSIGNED"; \
	test "$$UNSIGNED" -eq 0

clean:
	rm -rf build bin bin_net
