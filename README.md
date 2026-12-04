# SaVos и полная окклюзия пешеходов

Учебное исследование проверяет, как долго SaVos удерживает прогноз положения выбранного пешехода, когда тот полностью скрыт, и как на результат влияет фильтр достижимости.

К [исходному SaVos](SaVos%20original/README.md) добавлены генератор искусственной окклюзии MOT17, запуск модели по прошлым кадрам, опциональный гейт и скрипт сравнения. Адаптер оценивает видимую маску и оптический поток до окклюзии. Гейт отбрасывает боксы, центр которых выходит за пределы допустимого смещения от последнего видимого положения. Отчёт показывает удержание, пропуски, IoU, размеры боксов относительно GT и точность при выходе.

## Запуск из чистого клона

Команды для Windows PowerShell и Python 3.12. Пример использует последовательность MOT17-09-FRCNN из репозитория и опубликованные веса FishBowl. Инференс по умолчанию работает на CPU.

```powershell
git clone https://github.com/MiniLynx13/SaVos.git
Set-Location SaVos
py -3.12 -m venv .venv
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $python -m pip install torch numpy opencv-python Pillow
Set-Location 'SaVos original'

$checkpoint = '.\FISHBOWL_release_model.ckpt'
Invoke-WebRequest -Uri 'https://dgl-data.s3.us-west-2.amazonaws.com/dataset/SaVos_release/FISHBOWL/FISHBOWL_release_model.ckpt' -OutFile $checkpoint

$sequence = '..\mot17\train\MOT17-09-FRCNN'
$episode = '.\mot17_runs\mot09_id1_10'
$baseline = "${episode}_baseline"
$gated = "${episode}_gated"

& $python mot17_occlusion.py --sequence $sequence --track-id 1 --start 7 --length 10 --output $episode
& $python run_mot17.py --episode $episode --checkpoint $checkpoint --max-box-scale 1.25 --output $baseline
& $python run_mot17.py --episode $episode --checkpoint $checkpoint --max-box-scale 1.25 --output $gated --gate
& $python compare_mot17.py --episode $episode --baseline $baseline --gated $gated
```

## Воспроизведение таблиц статьи

Из каталога `SaVos original` используйте Python 3.12.0 и веса FishBowl, скачанные по команде выше. Пакеты для этого прогона закреплены в `requirements-mot17.txt`. Скрипт проверяет SHA-256 весов `27d58c742cfc92d44a458260d9a3393dc551d89bf80519f8ba72f1c97475fd6b`.

```powershell
& $python -m pip install -r requirements-mot17.txt
& $python -B -m unittest test_mot17_evaluation
& $python -B run_article_pilot.py
& $python -B run_article_series.py
```

Первая команда инференса обновляет `mot17_runs/article_pilot/summary.json` для пяти окон статьи. В MOT17-09, ID 1, оценочное окно занимает кадры 7–8. В отрицательном окне MOT17-10, ID 22, прогноз начинается на кадре 35, оценка охватывает кадры 39–43. Вторая команда воспроизводит отдельную десятикадровую серию по зафиксированному манифесту. В обеих папках сохраняются параметры окон, покадровые прогнозы, состояния LSTM и версии среды.

Для других одиночных эпизодов замените последовательность, ID, начало, длительность и имя папки вывода. При повторном одиночном прогоне задайте новые папки для клипа и прогнозов.

Кадры и `predictions.json` сохраняются в папках прогонов. Сравнение записывается в `SaVos original/mot17_runs/motXX_idYY_cmpare.txt`. Для показанного примера это `mot09_id1_cmpare.txt`. При сравнении другой пары прогонов того же трека отчёт обновляется.
