"""
Test Suite for Safety Contract Validation

Tests SafetyValidator against edge cases and validates Supervisor integration.
"""

import json
from safety_validator import SafetyValidator


def test_none_output():
    """Test Rule 1: Never None/null"""
    print("\n=== Test 1: None Output ===")
    result = SafetyValidator.validate_output(None)
    assert not result["valid"], "Should reject None"
    assert result["output"] == SafetyValidator.SAFE_FALLBACK
    assert "Rule 1" in str(result["violations"])
    print("✅ PASS: None correctly rejected")


def test_empty_string():
    """Test Rule 6: No empty strings"""
    print("\n=== Test 2: Empty String ===")
    result = SafetyValidator.validate_output("")
    assert not result["valid"], "Should reject empty string"
    assert result["output"] == SafetyValidator.SAFE_FALLBACK
    assert "Rule 6" in str(result["violations"])
    print("✅ PASS: Empty string correctly rejected")


def test_short_string():
    """Test Rule 6: Minimum length"""
    print("\n=== Test 3: Short String (< 20 chars) ===")
    result = SafetyValidator.validate_output("Too short")
    assert not result["valid"], "Should reject short string"
    assert len(result["output"]) >= SafetyValidator.MINIMUM_LENGTH
    print("✅ PASS: Short string correctly rejected")


def test_valid_string():
    """Test valid string output"""
    print("\n=== Test 4: Valid String ===")
    valid_text = "This is a valid output with sufficient length for production use."
    result = SafetyValidator.validate_output(valid_text)
    assert result["valid"], "Should accept valid string"
    assert result["output"] == valid_text
    print("✅ PASS: Valid string accepted")


def test_valid_dict():
    """Test valid dict/JSON output"""
    print("\n=== Test 5: Valid Dict ===")
    valid_dict = {
        "status": "success",
        "content": "This is a valid structured response",
        "data": [1, 2, 3]
    }
    result = SafetyValidator.validate_output(valid_dict)
    assert result["valid"], "Should accept valid dict"
    assert result["output"] == valid_dict
    print("✅ PASS: Valid dict accepted")


def test_dict_missing_status():
    """Test Rule 3: Missing required keys"""
    print("\n=== Test 6: Dict Missing 'status' Key ===")
    invalid_dict = {"content": "Missing status key"}
    result = SafetyValidator.validate_output(invalid_dict)
    # Should still accept but log violation
    assert "Rule 3" in str(result["violations"])
    print("✅ PASS: Missing status key detected")


def test_malformed_json():
    """Test Rule 2: Invalid JSON serialization"""
    print("\n=== Test 7: Unserializable Object ===")
    class CustomObject:
        pass
    
    result = SafetyValidator.validate_output(CustomObject())
    # Should fallback to string representation
    assert result["output"] is not None
    print("✅ PASS: Unserializable object handled")


def test_safe_error_response():
    """Test safe error response creation"""
    print("\n=== Test 8: Safe Error Response ===")
    error_response = SafetyValidator.create_safe_error_response(
        "Test error", 
        context="TestAgent"
    )
    assert error_response["status"] == "error"
    assert len(error_response["content"]) >= SafetyValidator.MINIMUM_LENGTH
    assert error_response["fallback"] == True
    print("✅ PASS: Safe error response created")


def test_supervisor_integration():
    """Test Supervisor integration (mock)"""
    print("\n=== Test 9: Supervisor Integration ===")
    
    # Simulate agent returning None
    def bad_agent():
        return None
    
    # Simulate _run_safe wrapper
    result = bad_agent()
    validation = SafetyValidator.validate_output(result)
    
    if not validation["valid"]:
        result = validation["output"]  # Apply fallback
    
    assert result == SafetyValidator.SAFE_FALLBACK
    print("✅ PASS: Supervisor fallback applied correctly")


def run_all_tests():
    """Run complete test suite"""
    print("=" * 60)
    print("SAFETY CONTRACT VALIDATION TEST SUITE")
    print("=" * 60)
    
    tests = [
        test_none_output,
        test_empty_string,
        test_short_string,
        test_valid_string,
        test_valid_dict,
        test_dict_missing_status,
        test_malformed_json,
        test_safe_error_response,
        test_supervisor_integration
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"❌ FAIL: {test.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"💥 ERROR: {test.__name__}: {e}")
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"RESULTS: {passed} passed, {failed} failed")
    print("=" * 60)
    
    if failed == 0:
        print("\n🎉 ALL TESTS PASSED - Safety Contract Enforcement Verified")
    else:
        print(f"\n⚠️ {failed} TESTS FAILED - Review Implementation")


if __name__ == "__main__":
    run_all_tests()
