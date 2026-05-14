#!/usr/bin/env python3
"""
Demo script showing Hugging Face LLM integration.
Run this to test the free Hugging Face provider.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import os
from core.llm_client import get_llm_client
from langchain_core.messages import HumanMessage, SystemMessage

def demo_huggingface():
    """Demo the Hugging Face LLM provider."""

    # Set environment variables for Hugging Face
    os.environ['LLM_PROVIDER'] = 'huggingface'
    os.environ['HUGGINGFACE_MODEL'] = 'gpt2'
    os.environ['HUGGINGFACE_API_TOKEN'] = os.getenv('HUGGINGFACE_API_TOKEN', '')

    if not os.getenv('HUGGINGFACE_API_TOKEN'):
        print("❌ HUGGINGFACE_API_TOKEN not set!")
        print("Get a free token from: https://huggingface.co/settings/tokens")
        print("Then run: export HUGGINGFACE_API_TOKEN=your_token_here")
        return

    try:
        print("🤖 Creating Hugging Face LLM client...")
        llm = get_llm_client()
        print(f"✅ Client created: {type(llm).__name__}")

        print("\n🧪 Testing with a simple prompt...")
        messages = [
            SystemMessage(content="You are a helpful assistant. Keep responses concise."),
            HumanMessage(content="What is AFRIS? Explain in one sentence.")
        ]

        response = llm.invoke(messages)
        print(f"📝 Response: {response.content}")

        print("\n✅ Hugging Face integration working!")

    except Exception as e:
        print(f"❌ Error: {e}")
        print("Make sure your Hugging Face token is valid and has inference API access.")

if __name__ == "__main__":
    demo_huggingface()