import argparse
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    input_groups = sorted([
        f.replace(".tar.gz", "")
        for f in os.listdir(args.input_dir)
        if f.endswith(".tar.gz")
    ])

    output_groups = sorted([
        d for d in os.listdir(args.output_dir)
        if os.path.isdir(os.path.join(args.output_dir, d))
    ])

    input_set = set(input_groups)
    output_set = set(output_groups)

    missing = sorted(input_set - output_set)
    extra = sorted(output_set - input_set)

    print(f"Total input groups: {len(input_set)}")
    print(f"Total extracted groups: {len(output_set)}")

    if missing:
        print("Missing groups:")
        for m in missing:
            print(m)
    else:
        print("No missing groups")

    if extra:
        print("Unexpected extra groups:")
        for e in extra:
            print(e)
    else:
        print("No extra groups")

if __name__ == "__main__":
    main()