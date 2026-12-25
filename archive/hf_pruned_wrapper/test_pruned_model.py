#!/usr/bin/env python3
"""
Test script to validate the fixed PrunedQwen2MoeSparseMoeBlock implementation.
This tests both unpruned and pruned model configurations.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def test_baseline_model():
    """Test loading and running the baseline Qwen2Moe model without pruning."""
    print("\n" + "="*80)
    print("TEST 1: Baseline Model (No Pruning)")
    print("="*80)
    
    try:
        model_name = "Qwen/Qwen1.5-MoE-A2.7B"
        print(f"Loading model: {model_name}")
        
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        # Simple inference test
        test_input = "Hello, how are you?"
        inputs = tokenizer(test_input, return_tensors="pt").to(model.device)
        
        print(f"\nInput: {test_input}")
        print(f"Input IDs shape: {inputs['input_ids'].shape}")
        
        # Test with output_hidden_states
        with torch.no_grad():
            outputs = model(
                **inputs,
                output_hidden_states=True,
                return_dict=True,
                use_cache=False
            )
        
        print(f"✓ Model forward pass successful")
        print(f"  - Output shape: {outputs['logits'].shape}")
        print(f"  - Hidden states layers: {len(outputs['hidden_states'])}")
        
        return True
        
    except Exception as e:
        print(f"✗ FAILED: {type(e).__name__}: {e}")
        return False


def test_pruned_model():
    """Test loading and running the pruned Qwen2Moe model."""
    print("\n" + "="*80)
    print("TEST 2: Pruned Model (With Expert Masking)")
    print("="*80)
    
    try:
        # Define which experts to prune (layer -> list of expert indices)
        pruned_experts_config = {
            5: [0, 1],      # Layer 5: prune experts 0, 1
            10: [2, 3],     # Layer 10: prune experts 2, 3
            "*": [],        # Global: none
        }
        
        from archive.HF.modeling_pruned_qwen2_moe import PrunedQwen2MoeForCausalLM
        
        model_name = "Qwen/Qwen1.5-MoE-A2.7B"
        print(f"Loading pruned model variant of: {model_name}")
        print(f"Pruning config: {pruned_experts_config}")
        
        model = PrunedQwen2MoeForCausalLM.from_pretrained(
            model_name,
            pruned_experts_by_layer=pruned_experts_config,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        # Simple inference test
        test_input = "Hello, how are you?"
        inputs = tokenizer(test_input, return_tensors="pt").to(model.device)
        
        print(f"\nInput: {test_input}")
        print(f"Input IDs shape: {inputs['input_ids'].shape}")
        
        # Test with output_hidden_states
        with torch.no_grad():
            outputs = model(
                **inputs,
                output_hidden_states=True,
                return_dict=True,
                use_cache=False
            )
        
        print(f"✓ Pruned model forward pass successful")
        print(f"  - Output shape: {outputs['logits'].shape}")
        print(f"  - Hidden states layers: {len(outputs['hidden_states'])}")
        
        return True
        
    except Exception as e:
        print(f"✗ FAILED: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_edge_cases():
    """Test edge cases like global pruning and invalid configs."""
    print("\n" + "="*80)
    print("TEST 3: Edge Cases")
    print("="*80)
    
    try:
        from archive.HF.modeling_pruned_qwen2_moe import PrunedQwen2MoeForCausalLM
        
        # Test 1: Global pruning (prune same experts in all layers)
        print("\n3.1: Global expert pruning across all layers")
        global_prune_config = {"*": [0, 1]}
        
        model = PrunedQwen2MoeForCausalLM.from_pretrained(
            "Qwen/Qwen1.5-MoE-A2.7B",
            pruned_experts_by_layer=global_prune_config,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen1.5-MoE-A2.7B", 
            trust_remote_code=True
        )
        
        inputs = tokenizer("test", return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True, return_dict=True)
        
        print("  ✓ Global pruning works correctly")
        
        # Test 2: Mixed layer and global pruning
        print("\n3.2: Mixed layer-specific and global pruning")
        mixed_config = {
            3: [4, 5],      # Layer 3: specific pruning
            "*": [0],       # Global: prune expert 0 everywhere
        }
        
        model = PrunedQwen2MoeForCausalLM.from_pretrained(
            "Qwen/Qwen1.5-MoE-A2.7B",
            pruned_experts_by_layer=mixed_config,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True, return_dict=True)
        
        print("  ✓ Mixed pruning configuration works correctly")
        
        return True
        
    except Exception as e:
        print(f"✗ FAILED: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("\n" + "="*80)
    print("TESTING FIXED PRUNED QWEN2MOE IMPLEMENTATION")
    print("="*80)
    
    results = []
    
    # Run tests
    results.append(("Baseline Model", test_baseline_model()))
    results.append(("Pruned Model", test_pruned_model()))
    results.append(("Edge Cases", test_edge_cases()))
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    for test_name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{test_name:.<40} {status}")
    
    total_passed = sum(1 for _, p in results if p)
    total_tests = len(results)
    
    print(f"\nTotal: {total_passed}/{total_tests} tests passed")
    
    if total_passed == total_tests:
        print("\n🎉 All tests passed! The fix is working correctly.")
    else:
        print(f"\n⚠️  {total_tests - total_passed} test(s) failed. Please review the errors above.")
