# Define your source directories
$sourceDirs = @(
    "C:\Users\munib\Downloads\nir_seg_training_data\date-20251028_time-1500_strain-ISg5HT_condition-starvedpatch_worm001",
    "C:\Users\munib\Downloads\nir_seg_training_data\date-20260626_strain-ISg5HT_condition-starvedpatch_worm004",
    "C:\Users\munib\Downloads\nir_seg_training_data\date-20260701_strain-EXg5HT_condition-starvedpatch_worm002",
	"C:\Users\munib\Downloads\nir_seg_training_data\date-20251223_strain-ISg5HT_condition-fedpatch_worm001"
)

# Define output directory
$outputDir = "C:\Users\munib\Downloads\nir_seg_training_data\combined_data"

# Create output directory if it doesn't exist
if (-not (Test-Path $outputDir)) {
    New-Item -ItemType Directory -Path $outputDir | Out-Null
    Write-Host "Created output directory: $outputDir"
}

$fileCounter = 0

# Process each source directory
foreach ($sourceDir in $sourceDirs) {
    Write-Host "`nProcessing directory: $sourceDir"
    
    # Get all PNG files in the directory
    $pngFiles = Get-ChildItem -Path $sourceDir -Filter "*.png" | Sort-Object BaseName
    
    foreach ($pngFile in $pngFiles) {
        $baseName = $pngFile.BaseName
        
        # Find corresponding JSON file
        $jsonFile = Get-ChildItem -Path $sourceDir -Filter "$baseName.json" -ErrorAction SilentlyContinue
        
        if ($jsonFile) {
            # Create new unique names (e.g., image_000000, image_000001)
            $newName = "image_$(($fileCounter).ToString('D6'))"
            $newPngName = "$newName.png"
            $newJsonName = "$newName.json"
            
            # Copy PNG file with new name
            Copy-Item -Path $pngFile.FullName -Destination (Join-Path $outputDir $newPngName)
            
            # Read JSON and update only the imagePath field while preserving formatting
            $jsonContent = Get-Content -Path $jsonFile.FullName -Raw
            $updatedJsonContent = $jsonContent -replace '"imagePath":\s*"[^"]*"', "`"imagePath`": `"$newPngName`""
            
            # Write updated JSON to output directory
            Set-Content -Path (Join-Path $outputDir $newJsonName) -Value $updatedJsonContent -NoNewline
            
            Write-Host "  Copied: $($pngFile.Name) & $($jsonFile.Name) -> $newName.* (updated imagePath to '$newPngName')"
            
            $fileCounter++
        }
        else {
            Write-Warning "  No matching JSON for: $($pngFile.Name)"
        }
    }
}

Write-Host "`nComplete! Processed $fileCounter file pairs to: $outputDir"