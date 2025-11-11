import kagglehub

# Download latest version
path = kagglehub.dataset_download("abhiramasdf/emergency-vehicle-sirens-with-traffic-noise")

print("Path to dataset files:", path)