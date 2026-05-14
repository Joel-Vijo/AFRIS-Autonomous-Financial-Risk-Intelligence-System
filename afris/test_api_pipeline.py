from time import sleep

from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

print("=== API Smoke Test ===")

print("1) Health check")
resp = client.get("/health/live")
print("   status", resp.status_code, resp.json())

transaction = {
    "sender_name": "ABC Corp",
    "receiver_name": "John Smith",
    "amount": 5000.0,
    "currency": "USD",
    "description": "Consulting payment for advisory services",
    "sender_account": "GB29NWBK60161331926819",
    "receiver_account": "US12BANK1234567890",
}

print("2) Submit transaction")
resp = client.post("/api/v1/transactions/analyze", json={"transaction": transaction})
print("   status", resp.status_code)
print("   body", resp.text)

if resp.status_code != 202:
    raise SystemExit(1)

job = resp.json()
transaction_id = job.get("transaction_id")
print("   job_id", job.get("job_id"))
print("   transaction_id", transaction_id)

print("3) Poll status")
for i in range(30):
    sleep(2)
    resp = client.get(f"/api/v1/transactions/{transaction_id}/status")
    print(f"   poll {i+1}:", resp.status_code, resp.text)
    if resp.status_code != 200:
        break
    data = resp.json()
    status = data.get("status")
    if status in {"completed", "completed_with_warnings", "failed"}:
        print("   final status:", status)
        print("   report_id:", data.get("report_id"))
        break
else:
    print("   timed out waiting for completion")
    raise SystemExit(1)
