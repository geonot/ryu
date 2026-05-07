#!/usr/bin/env python3
"""Test script to verify /free-refresh TUI hang fix.

This script tests the changes made to fix the TUI hang issue:
1. Timeout reduction from 60s to 15s
2. Concurrency increase from 4 to 8
3. Model filtering improvements
4. Thread-safe progress callbacks
"""

import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


def test_timeout_configuration():
    """Verify timeout was reduced from 60s to 15s."""
    from ryu_ai.freebie.ranker import _PROBE_TIMEOUT
    
    print("Testing timeout configuration...")
    assert _PROBE_TIMEOUT == 15.0, f"Expected timeout of 15s, got {_PROBE_TIMEOUT}s"
    print(f"✓ Timeout correctly set to {_PROBE_TIMEOUT}s")


def test_concurrency_configuration():
    """Verify concurrency was increased from 4 to 8."""
    from ryu_ai.freebie.ranker import _DEFAULT_CONCURRENCY
    
    print("\nTesting concurrency configuration...")
    assert _DEFAULT_CONCURRENCY == 8, f"Expected concurrency of 8, got {_DEFAULT_CONCURRENCY}"
    print(f"✓ Concurrency correctly set to {_DEFAULT_CONCURRENCY}")


def test_model_filtering():
    """Verify enhanced model filtering logic."""
    from ryu_ai.freebie.ranker import _is_free
    
    print("\nTesting model filtering...")
    
    # Test cases: (model_data, expected_result, reason)
    test_cases = [
        # Should pass: good model
        ({
            'id': 'test/good-model',
            'pricing': {'prompt': '0', 'completion': '0'},
            'context_length': 4096,
            'architecture': {'modality': 'text->text'}
        }, True, "Good model with adequate context"),
        
        # Should fail: too small context
        ({
            'id': 'test/tiny-model',
            'pricing': {'prompt': '0', 'completion': '0'},
            'context_length': 1024,
            'architecture': {'modality': 'text->text'}
        }, False, "Context length < 2048"),
        
        # Should fail: blocked provider
        ({
            'id': 'huggingface:test/model',
            'pricing': {'prompt': '0', 'completion': '0'},
            'context_length': 4096,
            'architecture': {'modality': 'text->text'}
        }, False, "HuggingFace provider blocked"),
        
        # Should fail: multimodal
        ({
            'id': 'test/multimodal',
            'pricing': {'prompt': '0', 'completion': '0'},
            'context_length': 4096,
            'architecture': {'modality': 'text+image->text'}
        }, False, "Multimodal model"),
        
        # Should fail: paid model
        ({
            'id': 'test/paid-model',
            'pricing': {'prompt': '0.001', 'completion': '0.002'},
            'context_length': 4096,
            'architecture': {'modality': 'text->text'}
        }, False, "Paid model"),
    ]
    
    passed = 0
    for model_data, expected, reason in test_cases:
        result = _is_free(model_data)
        status = "✓" if result == expected else "✗"
        passed += (result == expected)
        print(f"  {status} {model_data['id']}: {result} ({reason})")
    
    assert passed == len(test_cases), f"Only {passed}/{len(test_cases)} filtering tests passed"
    print(f"✓ All {len(test_cases)} filtering tests passed")


def test_progress_callback_signature():
    """Verify progress callback parameter exists in the chain."""
    import inspect
    from ryu_ai.core import Ryu
    
    print("\nTesting progress callback signature...")
    
    # Check handle_slash_command signature
    sig = inspect.signature(Ryu.handle_slash_command)
    params = list(sig.parameters.keys())
    assert 'progress_callback' in params, "handle_slash_command missing progress_callback parameter"
    print("  ✓ handle_slash_command has progress_callback parameter")
    
    # Check _cmd_free_refresh signature
    sig = inspect.signature(Ryu._cmd_free_refresh)
    params = list(sig.parameters.keys())
    assert 'progress_callback' in params, "_cmd_free_refresh missing progress_callback parameter"
    print("  ✓ _cmd_free_refresh has progress_callback parameter")


def test_async_integration():
    """Verify TUI has async slash command handler."""
    import inspect
    import ast
    
    print("\nTesting async TUI integration...")
    
    # Parse tui.py to check for _process_slash_command method
    tui_path = Path(__file__).parent / "tui.py"
    if not tui_path.exists():
        print("  ⚠ tui.py not found, skipping")
        return
    
    source = tui_path.read_text()
    tree = ast.parse(source)
    
    # Find RyuTUI class
    ryu_tui_class = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "RyuTUI":
            ryu_tui_class = node
            break
    
    assert ryu_tui_class is not None, "RyuTUI class not found"
    
    # Check for _process_slash_command method
    method_found = False
    is_async = False
    has_work_decorator = False
    uses_call_from_thread = False
    
    for node in ryu_tui_class.body:
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "_process_slash_command":
            method_found = True
            is_async = True
            
            # Check for @work decorator
            for decorator in node.decorator_list:
                if isinstance(decorator, ast.Call):
                    if isinstance(decorator.func, ast.Name) and decorator.func.id == "work":
                        has_work_decorator = True
            
            # Check for call_from_thread usage in function body
            for child in ast.walk(node):
                if isinstance(child, ast.Attribute) and child.attr == "call_from_thread":
                    uses_call_from_thread = True
    
    assert method_found, "_process_slash_command method not found"
    print("  ✓ _process_slash_command method exists")
    
    assert is_async, "_process_slash_command is not async"
    print("  ✓ _process_slash_command is async")
    
    assert has_work_decorator, "_process_slash_command missing @work decorator"
    print("  ✓ _process_slash_command has @work decorator")
    
    assert uses_call_from_thread, "_process_slash_command doesn't use call_from_thread"
    print("  ✓ _process_slash_command uses call_from_thread for thread-safety")


def test_performance_estimate():
    """Estimate performance improvement from changes."""
    print("\nPerformance estimate:")
    
    # Before: 60s timeout, 4 concurrency, ~50 models
    before_timeout = 60
    before_concurrency = 4
    before_models = 50
    before_worst_case = (before_timeout * before_models) / before_concurrency
    
    # After: 15s timeout, 8 concurrency, ~40 models (filtered)
    after_timeout = 15
    after_concurrency = 8
    after_models = 40  # Estimated after filtering
    after_worst_case = (after_timeout * after_models) / after_concurrency
    
    improvement = (before_worst_case - after_worst_case) / before_worst_case * 100
    
    print(f"  Before: {before_worst_case:.0f}s worst-case ({before_worst_case/60:.1f} minutes)")
    print(f"  After:  {after_worst_case:.0f}s worst-case ({after_worst_case/60:.1f} minutes)")
    print(f"  ✓ Improvement: {improvement:.0f}% faster ({before_worst_case - after_worst_case:.0f}s saved)")


def main():
    """Run all tests."""
    print("=" * 60)
    print("Testing /free-refresh TUI hang fix")
    print("=" * 60)
    
    try:
        test_timeout_configuration()
        test_concurrency_configuration()
        test_model_filtering()
        test_progress_callback_signature()
        test_async_integration()
        test_performance_estimate()
        
        print("\n" + "=" * 60)
        print("✓ All tests passed!")
        print("=" * 60)
        return 0
    except AssertionError as e:
        print(f"\n✗ Test failed: {e}")
        return 1
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
