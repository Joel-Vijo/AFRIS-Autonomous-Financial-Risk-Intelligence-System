import asyncio
from orchestrator.graph import run_pipeline

async def test():
    tx = {
        'id': 'test-123',
        'sender_name': 'John Doe',
        'receiver_name': 'Global Holdings Ltd (Cayman)',
        'amount': 250000.0,
        'currency': 'USD',
        'description': 'Consulting fees'
    }
    
    def log_progress(stage, pct):
        pass
        
    res = await run_pipeline(tx, progress_callback=log_progress)
    print("Errors in pipeline:")
    print(res.get('errors'))

if __name__ == "__main__":
    asyncio.run(test())
