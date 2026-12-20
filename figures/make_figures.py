import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
import sys, os

OUT = sys.argv[1]
plt.rcParams['font.family'] = 'Liberation Sans'
NAVY = '#1A3A5C'; INK = '#1F2937'; GREY = '#4B5563'
PAL = {6: ('#5B2C83', '#EFE7F6'), 5: ('#1A3A5C', '#E8F0F8'), 4: ('#1F6FA8', '#E6F2FB'),
       3: ('#0F7B73', '#E2F4F2'), 2: ('#B5500F', '#FCEBDD'), 1: ('#4B5563', '#F1F3F5')}

def box(ax, x, y, w, h, title, sub=None, ec=NAVY, fc='white', lw=1.4, ts=10, ss=8.5, tc=INK, bold=True, r=0.02):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', ec=ec, fc=fc, lw=lw))
    if sub:
        ax.text(x + w/2, y + h*0.62, title, ha='center', va='center', fontsize=ts, color=tc, weight='bold' if bold else 'normal', linespacing=1.15)
        ax.text(x + w/2, y + h*0.27, sub, ha='center', va='center', fontsize=ss, color=GREY, linespacing=1.15)
    else:
        ax.text(x + w/2, y + h/2, title, ha='center', va='center', fontsize=ts, color=tc, weight='bold' if bold else 'normal', linespacing=1.15)

def arrow(ax, p, q, c=NAVY, lw=1.6, style='-|>', rad=0.0, ms=12):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=c, lw=lw,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))

def canvas(wi, hi, W, H):
    fig = plt.figure(figsize=(wi, hi), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    return fig, ax

def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=300, facecolor='white')
    plt.close(fig)

# ---------------- Figure 1: six-tier architecture
fig, ax = canvas(7.7, 6.6, 15.4, 13.2)
layers = {
 6: ('Tier 6', 'Generative AI and\nLLM Intelligence', [('LLM Decision\nSupport', 'Recommendations'), ('RAG Retrieval', 'Vector database'), ('Report\nGeneration', 'Summaries, memos'), ('Human Review', 'Escalation queue')]),
 5: ('Tier 5', 'AI/ML\nIntelligence', [('Demand\nForecasting', 'XGBoost + Prophet'), ('Dynamic\nPricing', 'PPO agent'), ('Anomaly\nDetection', 'Isolation forest'), ('Route\nOptimization', 'OR-Tools')]),
 4: ('Tier 4', 'Cloud Analytics and\nDistributed Compute', [('Apache Spark', 'Batch analytics'), ('Ray', 'Distributed training'), ('Delta Lake', 'Lakehouse storage'), ('MLflow', 'Model registry')]),
 3: ('Tier 3', 'Real-Time Stream\nProcessing', [('Apache Kafka', 'Event bus'), ('Apache Flink', 'Stream jobs'), ('Schema Registry', 'Data contracts'), ('Alert Engine', 'Rules and triggers')]),
 2: ('Tier 2', 'Robotics, Automation,\nand Edge', [('AGV / AMR Fleet', 'Mobile robots'), ('Robotic Pick\nArms', 'Vision-guided'), ('Edge ML Nodes', 'ONNX Runtime'), ('Digital Twin\nSync', 'State mirror')]),
 1: ('Tier 1', 'IoT Data\nAcquisition', [('RFID / Barcode', 'Asset events'), ('Temp / Humidity\nSensors', 'Cold chain'), ('GPS / Telematics', 'Fleet tracking'), ('Vision Cameras', 'Inspection')]),
}
rowh, gap, y0 = 1.85, 0.3, 0.2
for k in range(1, 7):
    ec, fc = PAL[k]
    y = y0 + (k - 1) * (rowh + gap)
    ax.add_patch(FancyBboxPatch((0.2, y), 13.6, rowh, boxstyle='round,pad=0,rounding_size=0.08', ec=ec, fc=fc, lw=1.3))
    ax.add_patch(FancyBboxPatch((0.2, y), 2.7, rowh, boxstyle='round,pad=0,rounding_size=0.08', ec=ec, fc=ec, lw=1.3))
    tag, name, items = layers[k]
    ax.text(1.55, y + rowh*0.72, tag, ha='center', va='center', color='white', fontsize=10.5, weight='bold')
    ax.text(1.55, y + rowh*0.36, name, ha='center', va='center', color='white', fontsize=8.6, linespacing=1.15)
    bw = 2.55
    for j, (t, s) in enumerate(items):
        box(ax, 3.15 + j * (bw + 0.12), y + 0.18, bw, rowh - 0.36, t, s, ec=ec, ts=9, ss=7.8)
# right side flow arrows
top = y0 + 6 * rowh + 5 * gap
arrow(ax, (14.25, y0 + 0.2), (14.25, top - 0.2), c=NAVY, lw=2)
arrow(ax, (14.7, top - 0.2), (14.7, y0 + 0.2), c='#B5500F', lw=2)
ax.text(14.25, top/2 + 1.6, 'events and features', rotation=90, ha='right', va='center', fontsize=8.5, color=NAVY)
ax.text(14.85, top/2 - 1.6, 'decisions and actions', rotation=90, ha='left', va='center', fontsize=8.5, color='#B5500F')
save(fig, 'fig1.png')

# ---------------- Figure 2: IoT pipeline
fig, ax = canvas(7.5, 4.3, 15, 8.6)
srcs = ['RFID\nReader', 'Temperature\nSensor', 'GPS\nUnit', 'Vision\nCamera', 'Weight\nScale', 'Smart\nShelf']
for j, s in enumerate(srcs):
    x = 0.4 + j * 2.4
    box(ax, x, 7.0, 2.1, 1.3, s, ec=PAL[1][0], fc=PAL[1][1], ts=9.5)
    arrow(ax, (x + 1.05, 7.0), (x + 1.05, 6.35), c=PAL[1][0])
box(ax, 0.4, 4.9, 14.2, 1.45, 'Edge Intelligence', 'Filter and compress  |  Enrich and sign  |  ONNX inference  |  Local buffer during outages', ec=PAL[2][0], fc=PAL[2][1], ts=11, ss=9)
arrow(ax, (3.9, 4.9), (3.9, 4.0), c=PAL[4][0], lw=2); ax.text(4.1, 4.45, 'Hot path (sub-second)', fontsize=9, color=PAL[4][0], weight='bold', va='center')
arrow(ax, (11.1, 4.9), (11.1, 4.0), c=PAL[3][0], lw=2); ax.text(11.3, 4.45, 'Cold path (batch)', fontsize=9, color=PAL[3][0], weight='bold', va='center')
box(ax, 0.4, 2.45, 6.9, 1.55, 'Kafka + Flink Streaming', 'Windowed aggregation, joins, anomaly triggers', ec=PAL[4][0], fc=PAL[4][1], ts=11, ss=9)
box(ax, 7.7, 2.45, 6.9, 1.55, 'Delta Lake + Spark Batch', 'Historical analytics, model training, audit storage', ec=PAL[3][0], fc=PAL[3][1], ts=11, ss=9)
arrow(ax, (3.85, 2.45), (3.85, 1.75), c=PAL[4][0], lw=2)
arrow(ax, (11.15, 2.45), (11.15, 1.75), c=PAL[3][0], lw=2)
box(ax, 0.4, 0.3, 6.9, 1.45, 'ML Inference and Action Engine', ec=NAVY, fc=NAVY, tc='white', ts=11)
box(ax, 7.7, 0.3, 6.9, 1.45, 'Reporting and Model Retraining', ec=PAL[3][0], fc=PAL[3][0], tc='white', ts=11)
arrow(ax, (7.3, 1.25), (7.7, 1.25), c='#B5500F', lw=1.8, style='<|-|>', ms=10)
ax.text(7.5, 1.95, 'model\nupdates', ha='center', va='center', fontsize=8, color='#B5500F', linespacing=1.0)
save(fig, 'fig2.png')

# ---------------- Figure 3: model portfolio
fig, ax = canvas(7.5, 4.6, 15, 9.2)
import math
cx, cy = 7.5, 4.6
ax.add_patch(plt.Circle((cx, cy), 1.25, color=NAVY))
ax.text(cx, cy, 'AI\nOrchestration\nLayer', ha='center', va='center', color='white', fontsize=10.5, weight='bold', linespacing=1.15)
models = [('Demand Forecasting', 'XGBoost + Prophet,\nRidge stacking', 5), ('Anomaly Detection', 'Isolation forest\n+ SHAP', 3),
          ('Quality Inspection', 'YOLOv8 computer\nvision', 2), ('Inventory Policy', 'Safety stock,\nRL replenishment', 4),
          ('LLM Decision Support', 'RAG + LLM,\nconfidence gate', 6), ('Supplier Risk Scoring', 'NLP on supplier\ncommunications', 6),
          ('Route Optimization', 'OR-Tools vehicle\nrouting', 3), ('Dynamic Pricing', 'PPO reinforcement\nlearning', 5)]
pos = [(0.3, 6.6), (4.1, 7.35), (8.1, 7.35), (11.9, 6.6), (11.9, 0.95), (8.1, 0.2), (4.1, 0.2), (0.3, 0.95)]
bw, bh = 2.8, 1.6
for (t, s, c), (x, y) in zip(models, pos):
    ec, fc = PAL[c]
    bx, by = x + bw/2, y + bh/2
    d = math.hypot(bx - cx, by - cy); ux, uy = (bx - cx)/d, (by - cy)/d
    ax.plot([cx + ux*1.3, bx - ux*1.2], [cy + uy*1.3, by - uy*0.85], ls='--', color=ec, lw=1.4, zorder=0.5)
    box(ax, x, y, bw, bh, t, s, ec=ec, fc=fc, ts=9, ss=8)
save(fig, 'fig3.png')

# ---------------- Figure 4: warehouse workflow
fig, ax = canvas(7.5, 4.4, 15, 8.8)
zones = [('Inbound', PAL[1], ['Unloading\nRobot', 'Conveyor\nScanner', 'RFID\nGate']),
         ('Storage', PAL[4], ['Vision\nInventory', 'AS/RS\nCranes', 'AGV\nFleet']),
         ('Picking', PAL[3], ['Quality\nCV Check', 'Robotic\nPick Arm', 'AMR\nSorter']),
         ('Outbound', ('#1B7A3D', '#E3F4E8'), ['Dispatch\nAGV', 'Auto\nPacking', 'Label\nPrinter'])]
zw = 3.35
for j, (name, (ec, fc), items) in enumerate(zones):
    x = 0.3 + j * (zw + 0.35)
    ax.add_patch(FancyBboxPatch((x, 3.6), zw, 4.9, boxstyle='round,pad=0,rounding_size=0.1', ec=ec, fc=fc, lw=1.8))
    ax.text(x + zw/2, 8.05, name.upper() + ' ZONE', ha='center', va='center', fontsize=10.5, weight='bold', color=ec)
    box(ax, x + zw/2 - 0.75, 5.95, 1.5, 1.3, items[0], ec=ec, ts=8.5, bold=False)
    box(ax, x + 0.2, 4.0, 1.4, 1.3, items[1], ec=ec, ts=8.5, bold=False)
    box(ax, x + zw - 1.6, 4.0, 1.4, 1.3, items[2], ec=ec, ts=8.5, bold=False)
    if j < 3:
        arrow(ax, (x + zw + 0.02, 6.05), (x + zw + 0.33, 6.05), c=NAVY, lw=2.2, ms=14)
    arrow(ax, (x + zw/2, 2.75), (x + zw/2, 3.55), c='#B5500F', lw=1.6, style='<|-|>', ms=10)
ax.add_patch(FancyBboxPatch((0.3, 0.3), 14.4, 2.4, boxstyle='round,pad=0,rounding_size=0.1', ec='#B5500F', fc='#B5500F'))
ax.text(7.5, 2.0, 'Warehouse Management System (WMS) + Warehouse Control System (WCS)', ha='center', va='center', fontsize=11.5, color='white', weight='bold')
ax.text(7.5, 1.3, 'Task creation from order events (Algorithm 4)   |   Robot task allocation (Algorithm 3)', ha='center', va='center', fontsize=9.5, color='white')
ax.text(7.5, 0.75, 'Inventory positioning   |   Exception handling   |   Completion events to analytics', ha='center', va='center', fontsize=9.5, color='white')
save(fig, 'fig4.png')

# ---------------- Figure 5: GenAI decision support
fig, ax = canvas(7.7, 4.9, 15.4, 9.8)
ins = [('Structured Data', 'Inventory, sales,\nlogistics KPIs', 4), ('IoT Sensor Streams', 'Temperature, GPS,\nRFID events', 3),
       ('Unstructured Text', 'Supplier messages,\nnews, SOPs', 6), ('Anomaly Signals', 'ML flags,\nSHAP drivers', 2)]
for j, (t, s, c) in enumerate(ins):
    y = 7.75 - j * 2.2
    box(ax, 0.2, y, 3.2, 1.75, t, s, ec=PAL[c][0], fc=PAL[c][1], ts=9.5, ss=8)
    arrow(ax, (3.4, y + 0.87), (4.6, 5.35 + (1.5 - j) * 0.35), c=PAL[c][0], lw=1.4, rad=0.0)
box(ax, 4.6, 7.9, 4.6, 1.6, 'Vector Database (ChromaDB)', 'Supplier SLAs, incident history,\nprocedures, product specs', ec='#8A6D00', fc='#FFF8E1', ts=9.5, ss=8)
arrow(ax, (6.9, 7.9), (6.9, 6.55), c='#8A6D00', lw=1.6)
ax.text(7.05, 7.2, 'top-k retrieval', fontsize=8, color='#8A6D00', va='center')
box(ax, 4.6, 4.3, 4.6, 2.25, 'LLM Synthesis', 'Prompt assembly, k sampled\nresponses, structured JSON output', ec=PAL[6][0], fc=PAL[6][1], ts=11, ss=8.5, lw=2)
arrow(ax, (6.9, 4.3), (6.9, 3.65), c=NAVY, lw=1.6)
# gate diamond
gx, gy = 6.9, 2.6
ax.add_patch(Polygon([[gx, gy + 1.05], [gx + 2.0, gy], [gx, gy - 1.05], [gx - 2.0, gy]], closed=True, ec='#8A6D00', fc='#FFF8E1', lw=1.8))
ax.text(gx, gy + 0.18, 'Calibrated confidence', ha='center', va='center', fontsize=8.8, weight='bold', color='#6B5500')
ax.text(gx, gy - 0.3, '+ action guardrails', ha='center', va='center', fontsize=8.5, color='#6B5500')
box(ax, 10.3, 3.45, 4.4, 1.5, 'Auto-Execute', 'Within action and quantity limits', ec='#1B7A3D', fc='#E3F4E8', ts=10.5, ss=8.5)
box(ax, 10.3, 1.55, 4.4, 1.5, 'Human Review Queue', 'Operations team decides', ec='#B5500F', fc='#FCEBDD', ts=10.5, ss=8.5)
arrow(ax, (gx + 1.0, gy + 0.53), (10.3, 4.2), c='#1B7A3D', lw=1.8)
ax.text(8.35, 3.85, 'pass', fontsize=8.5, color='#1B7A3D', weight='bold')
arrow(ax, (gx + 1.0, gy - 0.53), (10.3, 2.3), c='#B5500F', lw=1.8)
ax.text(9.0, 1.75, 'fail', fontsize=8.5, color='#B5500F', weight='bold')
box(ax, 10.3, 0.1, 4.4, 1.05, 'Audit Log', 'All decisions and outcomes', ec=GREY, fc='#F1F3F5', ts=10, ss=8)
arrow(ax, (12.5, 1.55), (12.5, 1.15), c=GREY, lw=1.4)
ax.plot([14.7, 15.05, 15.05], [4.2, 4.2, 0.62], color=GREY, lw=1.4)
arrow(ax, (15.05, 0.62), (14.72, 0.62), c=GREY, lw=1.4)
arrow(ax, (10.3, 0.62), (gx, gy - 1.08), c=GREY, lw=1.4, rad=-0.25)
ax.text(8.0, 0.25, 'labeled outcomes recalibrate the gate', ha='center', fontsize=8.3, color=GREY, style='italic')
save(fig, 'fig5.png')
print('ok')
