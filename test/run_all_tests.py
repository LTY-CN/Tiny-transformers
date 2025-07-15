#!/usr/bin/env python3

import sys
import time
from test.models.test_gpt2 import run_all_tests as run_gpt2_tests
from test.models.test_llama import run_all_tests as run_llama_tests
from test.models.test_qwen2 import run_all_tests as run_qwen2_tests
from test.models.test_qwen3 import run_all_tests as run_qwen3_tests
from test.models.test_qwen3_moe import run_qwen3_moe_tests

def main():
    print("🚀 Running Tiny Transformers Test Suite")
    print("=" * 60)
    start_time = time.time()
    
    test_modules = [
        ("GPT2", run_gpt2_tests),
        ("LLaMA", run_llama_tests),
        ("Qwen2", run_qwen2_tests),
        ("Qwen3", run_qwen3_tests),
        ("Qwen3 MoE", run_qwen3_moe_tests),
    ]
    
    failed_tests = []
    
    for model_name, test_func in test_modules:
        print(f"\n{'=' * 20} {model_name} Tests {'=' * 20}")
        try:
            test_func()
            print(f"✅ {model_name} tests completed successfully!")
        except Exception as e:
            print(f"❌ {model_name} tests failed: {e}")
            failed_tests.append(model_name)
            import traceback
            traceback.print_exc()
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 Test Summary")
    print("=" * 60)
    
    total_tests = len(test_modules)
    passed_tests = total_tests - len(failed_tests)
    
    print(f"Total test modules: {total_tests}")
    print(f"Passed: {passed_tests}")
    print(f"Failed: {len(failed_tests)}")
    
    if failed_tests:
        print(f"Failed modules: {', '.join(failed_tests)}")
        sys.exit(1)
    else:
        print("🎉 All tests passed!")
    
    end_time = time.time()
    print(f"⏱️  Total runtime: {end_time - start_time:.2f}s")

if __name__ == "__main__":
    main() 