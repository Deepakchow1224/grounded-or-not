# Grounded or Not demonstration examples

These examples use fictional reference documents and self-written answers. The expected verdicts below are demonstration targets based on the reference text. They are **not actual predictions from the NLI model**. Model results can differ because claim extraction, retrieval, and NLI inference are heuristic or probabilistic.

Run the commands from the project root after installing the dependencies.

## Maple Grove Library: fully supported

Reference: [`maple_grove_library.txt`](maple_grove_library.txt)

AI-generated answer:

> Maple Grove Library is at 24 Cedar Avenue in Fairhaven. The library opened to the public in 2018. It offers free Wi-Fi.

Expected verdicts:

| Extracted claim | Expected verdict |
|---|---|
| Maple Grove Library is at 24 Cedar Avenue in Fairhaven. | Supported |
| The library opened to the public in 2018. | Supported |
| It offers free Wi-Fi. | Supported |

This example demonstrates direct support for each answer claim.

```bash
python main.py --reference examples/maple_grove_library.txt --answer "Maple Grove Library is at 24 Cedar Avenue in Fairhaven. The library opened to the public in 2018. It offers free Wi-Fi."
```

## Harborview Clinic: fully contradicted

Reference: [`harborview_clinic.txt`](harborview_clinic.txt)

AI-generated answer:

> Harborview Clinic is located at 81 Hill Road in Brookdale. The clinic opened in 2020. It has 30 examination rooms. Harborview Clinic operates every day of the week.

Expected verdicts:

| Extracted claim | Expected verdict |
|---|---|
| Harborview Clinic is located at 81 Hill Road in Brookdale. | Not Supported |
| The clinic opened in 2020. | Not Supported |
| It has 30 examination rooms. | Not Supported |
| Harborview Clinic operates every day of the week. | Not Supported |

This example demonstrates explicit contradictions in the address, opening year, room count, and operating days. The reference says the clinic operates Monday through Friday and is closed on Saturdays and Sundays.

```bash
python main.py --reference examples/harborview_clinic.txt --answer "Harborview Clinic is located at 81 Hill Road in Brookdale. The clinic opened in 2020. It has 30 examination rooms. Harborview Clinic operates every day of the week."
```

## Willow Creek Farm: mixed support and contradiction

Reference: [`willow_creek_farm.txt`](willow_creek_farm.txt)

AI-generated answer:

> Willow Creek Farm is in Milltown. It grows strawberries. The farm began operating in 2012. Willow Creek Farm offers home delivery.

Expected verdicts:

| Extracted claim | Expected verdict |
|---|---|
| Willow Creek Farm is in Milltown. | Supported |
| It grows strawberries. | Supported |
| The farm began operating in 2012. | Supported |
| Willow Creek Farm offers home delivery. | Not Supported |

This example demonstrates different verdicts within one answer, including a claim contradicted by the reference's statement that the farm does not offer home delivery.

```bash
python main.py --reference examples/willow_creek_farm.txt --answer "Willow Creek Farm is in Milltown. It grows strawberries. The farm began operating in 2012. Willow Creek Farm offers home delivery."
```
