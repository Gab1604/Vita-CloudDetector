param(
    [Parameter(Mandatory = $true)]
    [string]$SafePath,

    [Parameter(Mandatory = $true)]
    [string]$OutputDirectory
)

vita-cloud-detector sentinel2 `
    --input $SafePath `
    --output-dir $OutputDirectory `
    --resolution 10 `
    --process-max-unusable-percentage 30 `
    --reject-min-unusable-percentage 60 `
    --model-version 4.0 `
    --dtype fp32
