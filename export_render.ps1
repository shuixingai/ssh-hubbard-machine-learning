
$ErrorActionPreference = "Stop"
$app = New-Object -ComObject PowerPoint.Application
$pres = $app.Presentations.Open("C:\Users\32493\Desktop\量子机器学习进展汇报_SSH-Hubbard三栏对决_周元熹.pptx", -1, 0, 0)
$pres.Export("C:\Users\32493\Desktop\data_creation\report_final\render", "PNG", 1920, 1080)
$pres.Close()
$app.Quit()
Write-Host EXPORT-OK
