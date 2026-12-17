# MyFileCabiNet Test Questions

Use this folder as a watched test folder to exercise ingestion, routing, retrieval, and tabular SQL.

## Simple / conversational (should NOT return document citations)
- Hello
- Thank you
- What can you do?
- What folders do you have access to?

## Direct document lookup (should return citations)
- What is the refund window in the customer service policy?
- What are the phone support hours?
- How much notice is required to terminate the service agreement?
- What is the shipping total for Beta Logistics?
- When is the Q2 launch scheduled?
- What is the target sample size in the research design paper?
- What warranty does Acme need confirmed in the renewal email?
- What is the capacity of the training room in the floor plan?
- How many days of paid time off are offered in the benefits overview?
- What is the contract end date for Harbor Law Group?

## Tabular analytics (should use DuckDB SQL)
- What is the total invoice amount for Acme Supply in the CSV?
- What is the total actual amount in the Budget sheet of budget_2026.xlsx?
- How many active clients are in client_export.json?
- What is the sum of quantity times unit_price for Northwind Clinic in line_items.jsonl?

## Multi-hop / comparison (should reason across documents)
- Compare the refund terms in the customer service policy with the termination rules in the service agreement.
- Which active clients have contracts ending after 2026-12-31?
