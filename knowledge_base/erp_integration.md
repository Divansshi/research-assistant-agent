# ERP Integration Patterns

Enterprise resource planning (ERP) software combines core business records such as sales orders, purchasing, inventory, production and accounting in one system. Most companies also run specialist systems around it (WMS, MES, e-commerce stores, accounting packages), so keeping data in sync between systems is one of the most common integration problems.

## Integration methods

Point-to-point API integration connects two systems directly, which is quick to build but becomes hard to maintain as the number of systems grows. Middleware or an integration platform sits in the middle and translates between systems, so each one only needs one connection. Webhooks push an event to another system the moment something changes, for example "invoice created". Batch synchronisation moves data on a schedule, such as every hour or every night, which is simpler but means the systems are briefly out of date.

## Real-time versus batch

Real-time sync matters for stock levels and order status, where stale data causes overselling or wrong delivery promises. Batch sync is usually fine for reporting and for accounting entries that are reviewed at period end. Many designs use both: events for critical updates and a nightly reconciliation job to catch anything that was missed.

## Reliability: idempotency and retries

Network calls between systems fail sometimes, so integrations must retry. Retrying is only safe when operations are idempotent, meaning that sending the same request twice has the same effect as sending it once. A common technique is to attach a unique idempotency key or document number to every request, so the receiving system can ignore duplicates. Failed messages should go to a dead-letter queue where a person can inspect and replay them, instead of disappearing silently.

## Master data

Integrations break most often because of inconsistent master data: the same product with different codes in two systems, mismatched units of measure (cartons versus pieces), or different tax codes. Agreeing on one system of record for each type of master data, and mapping codes explicitly, prevents many sync errors.
