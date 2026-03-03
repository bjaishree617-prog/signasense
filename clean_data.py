import csv

input_file = "dataset/gestures.csv"
output_file = "dataset/cleaned_gestures.csv"

limits = {
    "hello": 101,
    "yes": 103,
    "no": 110,
    "thankyou": 100
}

counts = {
    "hello": 0,
    "yes": 0,
    "no": 0,
    "thankyou": 0
}

with open(input_file, 'r') as infile, open(output_file, 'w', newline='') as outfile:
    reader = csv.reader(infile)
    writer = csv.writer(outfile)

    header = next(reader)
    writer.writerow(header)

    for row in reader:
        label = row[-1]

        if label in limits:
            if counts[label] < limits[label]:
                writer.writerow(row)
                counts[label] += 1

print("Dataset cleaned successfully!")