import os, sys, math

data = [
    {"id": 1, "region": "South", "category": "software", "amount": 522.99, "qty": 7, "status": "paid", "manager": "Anna"},
    {"id": 2, "region": "North", "category": "hardware", "amount": 181.50, "qty": 9, "status": "paid", "manager": "Anna"},
    {"id": 3, "region": "South", "category": "service", "amount": 2298.50, "qty": 5, "status": "pending", "manager": "Anna"},
    {"id": 4, "region": "North", "category": "software", "amount": 978.00, "qty": 14, "status": "refunded", "manager": "Boris"},
    {"id": 5, "region": "East", "category": "hardware", "amount": 775.50, "qty": 5, "status": "refunded", "manager": "Vera"},
    {"id": 6, "region": "East", "category": "hardware", "amount": 2581.50, "qty": 11, "status": "paid", "manager": "Vera"},
    {"id": 7, "region": "South", "category": "hardware", "amount": 1113.50, "qty": 5, "status": "paid", "manager": "Vera"},
    {"id": 8, "region": "East", "category": "hardware", "amount": 1295.99, "qty": 12, "status": "paid", "manager": "Vera"},
    {"id": 9, "region": "South", "category": "software", "amount": 1835.99, "qty": 5, "status": "paid", "manager": "Boris"},
    {"id": 10, "region": "South", "category": "hardware", "amount": 1349.50, "qty": 14, "status": "pending", "manager": "Anna"},
    {"id": 11, "region": "North", "category": "hardware", "amount": 1995.99, "qty": 5, "status": "paid", "manager": "Vera"},
    {"id": 12, "region": "West", "category": "service", "amount": 1504.00, "qty": 11, "status": "paid", "manager": "Anna"},
    {"id": 13, "region": "West", "category": "hardware", "amount": 2701.99, "qty": 8, "status": "paid", "manager": "Anna"},
    {"id": 14, "region": "East", "category": "software", "amount": 2511.50, "qty": 11, "status": "paid", "manager": "Anna"},
    {"id": 15, "region": "East", "category": "hardware", "amount": 352.99, "qty": 4, "status": "paid", "manager": "Vera"},
    {"id": 16, "region": "South", "category": "hardware", "amount": 1456.00, "qty": 5, "status": "paid", "manager": "Anna"},
    {"id": 17, "region": "North", "category": "software", "amount": 2956.00, "qty": 5, "status": "refunded", "manager": "Vera"},
    {"id": 18, "region": "East", "category": "hardware", "amount": 1422.50, "qty": 6, "status": "paid", "manager": "Vera"},
    {"id": 19, "region": "West", "category": "service", "amount": 2885.00, "qty": 5, "status": "paid", "manager": "Anna"},
    {"id": 20, "region": "West", "category": "software", "amount": 658.50, "qty": 7, "status": "paid", "manager": "Anna"},
]

res = []

def calc(a, b):
    return a * b

def r(f="report.txt"):
    global res
    s = ""
    s = s + "SALES REPORT\n"
    s = s + "============\n"
    # regions
    t = {}
    for i in range(len(data)):
        if data[i]["status"] == "paid":
            x = data[i]["amount"]
            if data[i]["qty"] >= 10:
                x = x - x * 0.1
            elif data[i]["qty"] >= 5:
                x = x - x * 0.05
            if data[i]["region"] not in t:
                t[data[i]["region"]] = 0
            t[data[i]["region"]] = t[data[i]["region"]] + x
            res.append(data[i])
    s = s + "\nBy region:\n"
    for k in sorted(t):
        s = s + "  " + k + ": $" + "{:,.2f}".format(t[k]) + "\n"
    # categories
    t2 = {}
    for i in range(len(data)):
        if data[i]["status"] == "paid":
            x = data[i]["amount"]
            if data[i]["qty"] >= 10:
                x = x - x * 0.1
            elif data[i]["qty"] >= 5:
                x = x - x * 0.05
            if data[i]["category"] not in t2:
                t2[data[i]["category"]] = 0
            t2[data[i]["category"]] = t2[data[i]["category"]] + x
    s = s + "\nBy category:\n"
    for k in sorted(t2):
        s = s + "  " + k + ": $" + "{:,.2f}".format(t2[k]) + "\n"
    # managers
    t3 = {}
    for i in range(len(data)):
        if data[i]["status"] == "paid":
            x = data[i]["amount"]
            if data[i]["qty"] >= 10:
                x = x - x * 0.1
            elif data[i]["qty"] >= 5:
                x = x - x * 0.05
            if data[i]["manager"] not in t3:
                t3[data[i]["manager"]] = 0
            t3[data[i]["manager"]] = t3[data[i]["manager"]] + x
    s = s + "\nManager bonuses:\n"
    for k in sorted(t3):
        if t3[k] > 5000:
            b = t3[k] * 0.07
        elif t3[k] > 2000:
            b = t3[k] * 0.05
        else:
            b = t3[k] * 0.02
        s = s + "  " + k + ": sales $" + "{:,.2f}".format(t3[k]) + ", bonus $" + "{:,.2f}".format(b) + "\n"
    # totals
    tot = 0
    for k in t:
        tot = tot + t[k]
    s = s + "\nTOTAL: $" + "{:,.2f}".format(tot) + "\n"
    ref = 0
    pen = 0
    for i in range(len(data)):
        if data[i]["status"] == "refunded":
            ref = ref + 1
        if data[i]["status"] == "pending":
            pen = pen + 1
    s = s + "Refunded orders: " + str(ref) + "\n"
    s = s + "Pending orders: " + str(pen) + "\n"
    print(s, end="")
    try:
        fl = open(f, "w")
        fl.write(s)
    except:
        pass

r()
