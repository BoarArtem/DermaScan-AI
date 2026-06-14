from sklearn.model_selection import train_test_split
import os
import shutil

src = "Augmented"
dst = "DermaScan"

for class_name in os.listdir(src):
    class_path = os.path.join(src, class_name)
    images = os.listdir(class_path)

    train, test = train_test_split(images, test_size=0.2, random_state=42)
    val, test = train_test_split(test, test_size=0.2, random_state=42)

    for split, files in [("train", train), ("val", val), ("test", test)]:
        out_dir = os.path.join(dst, split, class_name)
        os.makedirs(out_dir, exist_ok=True)

        for f in files:
            shutil.copy(os.path.join(class_path, f), os.path.join(out_dir, f))

