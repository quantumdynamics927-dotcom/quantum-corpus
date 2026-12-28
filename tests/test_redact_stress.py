"""Adversarial synthetic redaction stress tests."""

from __future__ import annotations

from quantum_corpus.redact import redact_text
from quantum_corpus.secrets import mask_response, redaction_stress_test, scan_and_mask


def test_stress_test_perfect_recall_and_zero_false_positives():
    result = redaction_stress_test()
    assert result["synthetic"] is True
    assert result["positive_cases"] >= 20
    assert result["clean_cases"] >= 5
    assert result["detected"] == result["positive_cases"]
    assert result["recall"] == 1.0
    assert result["precision"] == 1.0
    assert result["false_positive_rate"] == 0.0
    assert result["false_positives"] == []
    assert result["gaps"] == []
    assert result["ingestion_recall"] == 1.0


def test_uppercase_and_mutated_token_variants_are_masked():
    variants = [
        "SK-ZQTEST7f3a9b2c4d1e0123456789",
        "HF_ZQTEST7f3a9b2c4d1e0123456789",
        "GHO_ZQTEST7f3a9b2c4d1e0123456789",
        "XOXB-ZQTEST-1234567890-abcdef",
        "akiaZQTEST1234ABCD",
        "0123456789ABCDEF0123456789ABCDEF",
    ]
    for value in variants:
        masked, findings = scan_and_mask(f"value {value} end")
        assert value not in masked, (value, masked, findings)
        assert findings


def test_clean_scientific_text_is_untouched():
    clean = [
        "HeH+ STO-3G 6-31G* cc-pVDZ L_norm T_5% epsilon=1e-7 (2e,2o)",
        "Bell state VQE H2 STO-3G CTQW L_norm GHZ ZZ crosstalk",
        "sha256: f27de6b6c1156f28; short id f27de6b6",
        "Quantum job d4mfq9l74pkc7388v73g on backend hw_alpha",
        "The OTOC circuit measures C(t) = -<[W(t), V]^2> with 8192 shots.",
    ]
    for text in clean:
        masked, findings = scan_and_mask(text)
        assert masked == text
        assert findings == []


def test_ingestion_layer_redacts_tokens_accounts_and_pem():
    token = "gho_ZQTEST7f3a9b2c4d1e0123456789"
    masked, counts = redact_text(f"token {token} and AccountId-ZQTEST1234")
    assert token not in masked
    assert "AccountId-ZQTEST1234" not in masked
    assert counts

    pem = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "ZQTESTPEMBODY\n"
        "-----END RSA PRIVATE KEY-----"
    )
    masked, counts = redact_text(pem)
    assert "ZQTESTPEMBODY" not in masked
    assert counts.get("private_key_block") == 1


def test_mask_response_keeps_clean_science_and_masks_nested_secrets():
    payload = {
        "answer": "HeH+ STO-3G L_norm T_5% 1e-7",
        "citations": [
            {"title": "Bell state VQE H2 STO-3G",
             "snippet": "contact analyst@example.test with sk-ZQTEST7f3a9b2c4d1e0123456789"},
        ],
    }
    masked = mask_response(payload)
    assert masked["answer"] == payload["answer"]
    snippet = masked["citations"][0]["snippet"]
    assert "analyst@example.test" not in snippet
    assert "sk-ZQTEST7f3a9b2c4d1e0123456789" not in snippet
    assert masked["citations"][0]["title"] == "Bell state VQE H2 STO-3G"
