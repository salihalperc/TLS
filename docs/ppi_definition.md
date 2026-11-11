# PPI Feature Definitions & Verification Report

Analysis performed on 500 training samples.

| Feature | Definition | Evidence (% rows matching) |
|---|---|---|
| **IPT Unit** | Inter-packet time unit (min: 0.000, median: 0.000, max: 115845.000) | ms (100.0%) |
| **First IPT** | First packet inter-packet time equals 0.0 | 100.0% |
| **PPI_ROUNDTRIPS** | Count of direction changes / 2 | 100.0% |
| **PPI_LEN** | Number of non-padded packets in PPI sequence | 100.0% |
| **PPI_DURATION** | Cumulative sum of inter-packet times | 100.0% |
| **BYTES** | Total flow bytes >= sum of packet payload sizes in PPI | 100.0% |
| **PACKETS** | Total flow packet count >= number of packets in PPI | 100.0% |
