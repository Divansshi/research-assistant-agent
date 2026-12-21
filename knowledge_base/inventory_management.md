# Inventory Management Fundamentals

Inventory management balances two costs: holding too much stock (cash tied up, storage space, risk of expiry or obsolescence) and holding too little (stockouts, lost sales, idle production lines). The classic tools below help decide how much to order and when.

## Economic Order Quantity (EOQ)

The economic order quantity is the order size that minimises the total of ordering costs and holding costs. The formula is EOQ = square root of (2 x D x S / H), where D is annual demand in units, S is the fixed cost of placing one order, and H is the cost of holding one unit for a year. For example, with annual demand of 10,000 units, an order cost of 50 and a holding cost of 2 per unit per year, EOQ is the square root of 500,000, which is about 707 units. EOQ assumes steady demand, so it works best for stable, predictable items.

## Safety stock and reorder point

Safety stock is extra stock kept to protect against uncertainty in demand or supplier lead time. A common formula when demand varies is safety stock = Z x standard deviation of daily demand x square root of lead time in days, where Z comes from the desired service level (about 1.65 for 95%). The reorder point is the stock level that triggers a new order: reorder point = average daily demand x lead time in days + safety stock.

## ABC analysis

ABC analysis ranks items by their annual consumption value (units used x unit cost). A items are the small group, often around 20% of items, that make up most of the value, roughly 70 to 80%. B items are the middle group and C items are the many low-value items. A items get tighter control, more frequent counting and closer forecasting; C items get simple rules.

## Stock rotation: FIFO and FEFO

FIFO (first in, first out) ships the oldest stock first. FEFO (first expired, first out) ships the stock with the nearest expiry date first, which matters for food, cosmetics and medicine. A WMS enforces these rules by directing pickers to specific batches or lots.
