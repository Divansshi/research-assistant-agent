# Manufacturing Execution Systems (MES)

A manufacturing execution system tracks and controls production on the factory floor as it happens. It turns a production plan from the ERP into work orders, tells operators what to make and how, collects data from machines and people, and reports what was actually produced, scrapped and consumed.

## Where MES sits: the ISA-95 model

The ISA-95 standard describes manufacturing IT in levels. Level 4 is business planning and logistics, usually the ERP. Level 3 is manufacturing operations management, which is where MES (and often WMS) sits. Levels 0 to 2 are the physical process, sensors and the control systems such as PLCs and SCADA. The MES connects the business plan at level 4 with the real-time machine data below level 3.

## Main functions

Typical MES functions are work order management, scheduling and dispatching, tracking materials consumed against the bill of materials, quality checks during production, labour tracking, and genealogy or traceability (recording which batches of raw material went into which finished goods). Traceability matters in food, pharmaceuticals and electronics, where a faulty batch may need to be recalled.

## Overall Equipment Effectiveness (OEE)

OEE is the most common measure of how well equipment is used. It is calculated as Availability x Performance x Quality. Availability is the share of planned time the machine actually ran. Performance compares actual speed with ideal speed. Quality is the share of good units out of total units made. For example, 90% availability, 95% performance and 98% quality give an OEE of about 83.8%.

## MES and WMS working together

When MES and WMS share data, raw materials can be staged at the production line just before they are needed, finished goods are put away as soon as they come off the line, and the ERP sees accurate stock and production figures without manual updates. Without that link, companies often see double data entry, stock that exists in the system but not on the floor, and production delays caused by missing materials.
