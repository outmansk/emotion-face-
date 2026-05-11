 $archivePath = "c:\Users\outman\Desktop\AI S4\projet vesion emotion\orojet emotion ibtissam\_archives_projet_obsolete"
New-Item -ItemType Directory -Force -Path $archivePath

$jupFiles = @('analyse_projet.md','add_upload_feature.py','Guide_Soutenance.md','Diagramme vierge (1).pdf')
foreach ($file in $jupFiles) { 
    Move-Item -Path "emotion projet jupyter\$file" -Destination $archivePath -ErrorAction SilentlyContinue 
}

$rootFiles = @('scripte.docx', 'temp_upload.jpg', 'images.jfif', 'téléchargement.jfif', 'images (1).jfif', 'test individuel.PNG', 'matrice de confusion.PNG', 'entrainment.PNG', 'matrice ....PNG', 'Graphiques affichés.PNG', 'model sauvgarder.PNG', '171120-smile-stock-njs-333p.webp', '5feb6b9db3da1e3dfca45e45_LARGE Fear.jpeg', '9-not-need-happy.jpg', 'femme_en_colere.avif', 'how-to-be-happy.jpg')
foreach ($file in $rootFiles) { 
    Move-Item -Path "..\$file" -Destination $archivePath -ErrorAction SilentlyContinue 
}

$ibtFiles = @('Capture interface.PNG', 'Capture teste image.PNG', 'execution entrainment.PNG', 'graphe accuracy 22.PNG', 'graphe accuracy.PNG')
foreach ($file in $ibtFiles) { 
    Move-Item -Path ".\$file" -Destination $archivePath -ErrorAction SilentlyContinue 
}

Write-Host "Ménage terminé!"
