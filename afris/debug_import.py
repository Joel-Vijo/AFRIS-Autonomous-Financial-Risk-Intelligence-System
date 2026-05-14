#!/usr/bin/env python
"""Debug script to find ConstrainedStr error."""
import sys
import traceback

print("=" * 60)
print("Testing imports for ConstrainedStr error...")
print("=" * 60)

# Test 1: Import entity extraction agent
print("\n1. Importing EntityExtractionAgent...")
try:
    from agents.entity_extraction_agent import EntityExtractionAgent
    print("   ✓ EntityExtractionAgent imported successfully")
except Exception as e:
    print(f"   ✗ ERROR: {type(e).__name__}: {e}")
    traceback.print_exc()
    sys.exit(1)

# Test 2: Import enrichment agent
print("\n2. Importing DataEnrichmentAgent...")
try:
    from agents.enrichment_agent import DataEnrichmentAgent
    print("   ✓ DataEnrichmentAgent imported successfully")
except Exception as e:
    print(f"   ✗ ERROR: {type(e).__name__}: {e}")
    traceback.print_exc()
    sys.exit(1)

# Test 3: Import risk scoring agent
print("\n3. Importing RiskScoringAgent...")
try:
    from agents.risk_scoring_agent import RiskScoringAgent
    print("   ✓ RiskScoringAgent imported successfully")
except Exception as e:
    print(f"   ✗ ERROR: {type(e).__name__}: {e}")
    traceback.print_exc()
    sys.exit(1)

# Test 4: Check for pydantic v1 usage
print("\n4. Checking pydantic version...")
try:
    import pydantic
    print(f"   ✓ Pydantic version: {pydantic.__version__}")
    if pydantic.__version__.startswith("1."):
        print("   ✗ WARNING: Pydantic v1 detected! Should be v2")
        sys.exit(1)
except Exception as e:
    print(f"   ✗ ERROR: {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("All imports successful!")
print("=" * 60)
