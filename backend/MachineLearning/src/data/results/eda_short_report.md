# Short EDA report for DDOS datasets

Dataset CIC-DDoS2019::cicddos2019_dataset.csv: rows=431371, cols=80, sampled=False
  - Label column: Label; top classes: {'DrDoS_NTP': 0.2813541012260908, 'TFTP': 0.22930841433476057, 'Benign': 0.2267908598399058, 'Syn': 0.11445600191018868, 'UDP': 0.041936059679487034}
  - NOTE: timestamp column not found; temporal features may be unavailable or named differently.
  - NOTE: IP/flow columns not found; graph features (hosts degree) may be unavailable.
Dataset CIC-IDS2017::Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv: rows=225745, cols=79, sampled=False
  - Label column:  Label; top classes: {'DDoS': 0.5671310549513832, 'BENIGN': 0.4328689450486168}
  - NOTE: timestamp column not found; temporal features may be unavailable or named differently.
  - NOTE: IP/flow columns not found; graph features (hosts degree) may be unavailable.
Dataset CIC-IDS2017::Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv: rows=286467, cols=79, sampled=False
  - Label column:  Label; top classes: {'PortScan': 0.5547933967961406, 'BENIGN': 0.4452066032038594}
  - NOTE: timestamp column not found; temporal features may be unavailable or named differently.
  - NOTE: IP/flow columns not found; graph features (hosts degree) may be unavailable.
Dataset CIC-IDS2017::Friday-WorkingHours-Morning.pcap_ISCX.csv: rows=191033, cols=79, sampled=False
  - Label column:  Label; top classes: {'BENIGN': 0.9897085843807091, 'Bot': 0.010291415619290908}
  - NOTE: timestamp column not found; temporal features may be unavailable or named differently.
  - NOTE: IP/flow columns not found; graph features (hosts degree) may be unavailable.
Dataset CIC-IDS2017::Monday-WorkingHours.pcap_ISCX.csv: rows=529918, cols=79, sampled=False
  - Label column:  Label; top classes: {'BENIGN': 1.0}
  - NOTE: timestamp column not found; temporal features may be unavailable or named differently.
  - NOTE: IP/flow columns not found; graph features (hosts degree) may be unavailable.
Dataset CIC-IDS2017::Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv: rows=288602, cols=79, sampled=False
  - Label column:  Label; top classes: {'BENIGN': 0.9998752607397038, 'Infiltration': 0.00012473926029618645}
  - NOTE: timestamp column not found; temporal features may be unavailable or named differently.
  - NOTE: IP/flow columns not found; graph features (hosts degree) may be unavailable.
Dataset CIC-IDS2017::Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv: rows=170366, cols=79, sampled=False
  - Label column:  Label; top classes: {'BENIGN': 0.9872040195813718, 'Web Attack � Brute Force': 0.008845661693060822, 'Web Attack � XSS': 0.003827054694011716, 'Web Attack � Sql Injection': 0.0001232640315555921}
  - NOTE: timestamp column not found; temporal features may be unavailable or named differently.
  - NOTE: IP/flow columns not found; graph features (hosts degree) may be unavailable.
Dataset CIC-IDS2017::Tuesday-WorkingHours.pcap_ISCX.csv: rows=445909, cols=79, sampled=False
  - Label column:  Label; top classes: {'BENIGN': 0.9689734901067258, 'FTP-Patator': 0.01780183849171019, 'SSH-Patator': 0.013224671401563996}
  - NOTE: timestamp column not found; temporal features may be unavailable or named differently.
  - NOTE: IP/flow columns not found; graph features (hosts degree) may be unavailable.
Dataset CIC-IDS2017::Wednesday-workingHours.pcap_ISCX.csv: rows=692703, cols=79, sampled=False
  - Label column:  Label; top classes: {'BENIGN': 0.6352376126565065, 'DoS Hulk': 0.33358163599695684, 'DoS GoldenEye': 0.014859182073702583, 'DoS slowloris': 0.008367222316057531, 'DoS Slowhttptest': 0.007938467135265763}
  - NOTE: timestamp column not found; temporal features may be unavailable or named differently.
  - NOTE: IP/flow columns not found; graph features (hosts degree) may be unavailable.
Dataset UNSW-NB15::UNSW_NB15_testing-set.csv: rows=82332, cols=45, sampled=False
  - Label column: label; top classes: {1: 0.5506000097167566, 0: 0.44939999028324346}
  - NOTE: timestamp column not found; temporal features may be unavailable or named differently.
Dataset UNSW-NB15::UNSW_NB15_training-set.csv: rows=175341, cols=45, sampled=False
  - Label column: label; top classes: {1: 0.6806223302022916, 0: 0.3193776697977085}
  - NOTE: timestamp column not found; temporal features may be unavailable or named differently.
Dataset CSV-01-12::DrDoS_DNS.csv: rows=200000, cols=88, sampled=True
  - Label column:  Label; top classes: {'DrDoS_DNS': 0.998995, 'BENIGN': 0.001005}
Dataset CSV-01-12::DrDoS_LDAP.csv: rows=200000, cols=88, sampled=True
  - Label column:  Label; top classes: {'DrDoS_LDAP': 0.999175, 'BENIGN': 0.000825}
Dataset CSV-01-12::DrDoS_MSSQL.csv: rows=200000, cols=88, sampled=True
  - Label column:  Label; top classes: {'DrDoS_MSSQL': 0.999475, 'BENIGN': 0.000525}
Dataset CSV-01-12::DrDoS_NetBIOS.csv: rows=200000, cols=88, sampled=True
  - Label column:  Label; top classes: {'DrDoS_NetBIOS': 0.99944, 'BENIGN': 0.00056}
Dataset CSV-01-12::DrDoS_NTP.csv: rows=125000, cols=88, sampled=True
  - Label column:  Label; top classes: {'DrDoS_NTP': 0.987544, 'BENIGN': 0.012456}
Dataset CSV-01-12::DrDoS_SNMP.csv: rows=200000, cols=88, sampled=True
  - Label column:  Label; top classes: {'DrDoS_SNMP': 0.99949, 'BENIGN': 0.00051}
Dataset CSV-01-12::DrDoS_SSDP.csv: rows=200000, cols=88, sampled=True
  - Label column:  Label; top classes: {'DrDoS_SSDP': 0.99969, 'BENIGN': 0.00031}
Dataset CSV-01-12::DrDoS_UDP.csv: rows=200000, cols=88, sampled=True
  - Label column:  Label; top classes: {'DrDoS_UDP': 0.999135, 'BENIGN': 0.000865}
Dataset CSV-01-12::Syn.csv: rows=160000, cols=88, sampled=True
  - Label column:  Label; top classes: {'Syn': 0.9997625, 'BENIGN': 0.0002375}
Dataset CSV-01-12::TFTP.csv: rows=200000, cols=88, sampled=True
  - Label column:  Label; top classes: {'TFTP': 0.99915, 'BENIGN': 0.00085}
Dataset CSV-01-12::UDPLag.csv: rows=370605, cols=88, sampled=False
  - Label column:  Label; top classes: {'UDP-lag': 0.9888182836173284, 'BENIGN': 0.009997166794835472, 'WebDDoS': 0.0011845495878361058}
Dataset CSV-03-11::LDAP.csv: rows=200000, cols=88, sampled=True
  - Label column:  Label; top classes: {'LDAP': 0.89613, 'NetBIOS': 0.1013, 'BENIGN': 0.00257}
Dataset CSV-03-11::MSSQL.csv: rows=200000, cols=88, sampled=True
  - Label column:  Label; top classes: {'MSSQL': 0.99441, 'LDAP': 0.004845, 'BENIGN': 0.000745}
Dataset CSV-03-11::NetBIOS.csv: rows=200000, cols=88, sampled=True
  - Label column:  Label; top classes: {'NetBIOS': 0.99972, 'BENIGN': 0.00028}
Dataset CSV-03-11::Portmap.csv: rows=191694, cols=88, sampled=False
  - Label column:  Label; top classes: {'Portmap': 0.9753043913737519, 'BENIGN': 0.024695608626248082}
Dataset CSV-03-11::Syn.csv: rows=200000, cols=88, sampled=True
  - Label column:  Label; top classes: {'Syn': 0.984685, 'BENIGN': 0.015315}
Dataset CSV-03-11::UDP.csv: rows=200000, cols=88, sampled=True
  - Label column:  Label; top classes: {'UDP': 0.986835, 'MSSQL': 0.012105, 'BENIGN': 0.00106}
Dataset CSV-03-11::UDPLag.csv: rows=75000, cols=88, sampled=True
  - Label column:  Label; top classes: {'Syn': 0.8426, 'UDP': 0.14950666666666668, 'BENIGN': 0.0056, 'UDPLag': 0.0022933333333333334}
