# Warehouse Management Systems (WMS)

A warehouse management system is software that controls the movement and storage of stock inside a warehouse. It records what is stored where, directs workers or machines to the right location, and keeps the inventory count in line with physical reality. A WMS usually sits beside an ERP system: the ERP owns orders, customers and accounting, while the WMS owns bins, pallets and picking tasks.

## Core processes

The main processes a WMS manages are receiving, putaway, storage, picking, packing and shipping. Receiving checks incoming goods against the purchase order or advance shipping notice. Putaway decides where each item goes, often using rules about product size, how often it sells, and storage conditions. Picking pulls items for customer orders. Packing and shipping confirm what left the building and create the documents carriers need.

## Picking strategies

Common picking strategies are discrete picking (one order at a time), batch picking (several orders picked together, then sorted), zone picking (each worker covers one area and orders pass between zones) and wave picking (orders released in timed groups that match carrier pickup times). Batch and wave picking reduce walking time, which is usually the largest share of a picker's day. The right choice depends on order volume, number of lines per order and warehouse layout.

## Choosing a picking strategy

Order profile matters most. When most orders have only one or two items, which is typical in e-commerce, batch picking usually works best: one picker collects many small orders in a single trip, which cuts walking time, and sorting afterwards is simple because each order has so few items. Zone picking suits larger warehouses and orders with many lines spread across different areas, because each worker stays in one zone and becomes fast there. For one- or two-item orders, zone picking adds handoffs and a consolidation step that bring little benefit. Zone picking also needs enough staff to cover every zone, so a small warehouse with a few pickers is usually better served by discrete or batch picking. Many growing operations start with batch picking and add zones or waves as order volume and staff numbers increase.

## Slotting

Slotting means deciding the best storage location for each product. Fast-moving items are placed close to packing stations and at waist height, so they are quick to reach. Good slotting is reviewed regularly, because demand changes with seasons and promotions. Poor slotting increases travel time and picking errors.

## Inventory accuracy and cycle counting

Inventory accuracy is the share of locations or items where the system count matches the physical count. Instead of closing the warehouse for a yearly full stock-take, many operations use cycle counting: a small set of locations is counted every day, so every item is counted several times a year. High-value or fast-moving items (A items in an ABC analysis) are counted more often. Barcode or RFID scanning at every movement is the main way to keep accuracy high, because it removes manual data entry.

## Benefits and metrics

Typical WMS metrics include order picking accuracy, order cycle time (from order release to shipment), units picked per labour hour, dock-to-stock time (from receipt to available for sale) and inventory accuracy. Real-time visibility of stock also lets sales teams promise delivery dates they can actually meet.
