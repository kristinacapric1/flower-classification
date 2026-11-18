from pathlib import Path

def test_expected_project_structure():
    root = Path(__file__).resolve().parents[1]
    assert (root / "scripts" / "download_data.py").exists()
    assert (root / "scripts" / "audit_data.py").exists()
    assert (root / "src" / "flower_classifier" / "models.py").exists()
