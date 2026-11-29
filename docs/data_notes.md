# 일별 자산 가격과 원화 평가 규칙

2026-11-19 한국시간에 Exa로 공급원 문서와 운용사 자료를 조사하고, Python 3.12.10에서 FinanceDataReader(이하 FDR) **0.9.202**의 실제 응답과 대조했다. 이날 PyPI 최신 버전도 0.9.202였다. 아래 가격은 모두 1좌 기준이며 환율 단위는 1달러당 원이다. [PyPI 배포본](https://pypi.org/project/finance-datareader/0.9.202/)

## 배당과 분배금

ETF 다섯 종목 모두 FDR의 Yahoo 경로에서 한 종목씩 받은 `Adj Close`를 세전 총수익의 근사로 쓴다. FDR은 Yahoo 일봉 API에 조정가격을 요청해 원 응답의 `adjclose`와 `close`를 각각 `Adj Close`와 `Close`로 반환한다. Yahoo는 조정종가에 분할, 배당, 자본이득 분배를 반영한다고 명시한다. 실제 SPY·IEF·GLD 응답에도 두 열이 있었다. GLD는 금 보유 신탁으로 소득 분배가 없어 두 열이 같은 것이 자연스럽다. [FDR Yahoo 리더](https://github.com/FinanceData/FinanceDataReader/blob/master/src/FinanceDataReader/yahoo/data.py) · [SPY 가격 열 정의](https://finance.yahoo.com/quote/SPY/history/) · [IEF 이력](https://finance.yahoo.com/quote/IEF/history/) · [GLD 이력](https://finance.yahoo.com/quote/GLD/history/) · [GLD 신탁 연차보고서](https://www.sec.gov/Archives/edgar/data/1222333/000143774925036305/gld20250930_10k.htm)

국내 6자리 코드를 그대로 넣으면 FDR은 네이버의 `Close`를 제공한다. 이 리더에는 별도의 배당 조정 열이나 분배금 필드가 없다. 하지만 열 이름만으로 분배금 미반영이라고 단정할 수 없다. 아래 두 분배락 표본에서 네이버 수익률은 Yahoo 조정종가 수익률에 가까웠다. **네이버의 전 기간 분배금 조정 정책은 미확인**이다. 또한 1980년부터 요청해도 이번 네이버 응답은 두 종목 모두 2014-08-27부터여서 2011년을 포함하지 못했다. 국내 ETF도 Yahoo 경로를 명시한 이유다. [FDR 공급원 선택](https://github.com/FinanceData/FinanceDataReader/blob/master/src/FinanceDataReader/data.py) · [네이버 리더](https://github.com/FinanceData/FinanceDataReader/blob/master/src/FinanceDataReader/naver/data.py) · [네이버 069500 원 응답](https://fchart.stock.naver.com/sise.nhn?timeframe=day&count=6000&requestType=0&symbol=069500) · [네이버 148070 원 응답](https://fchart.stock.naver.com/sise.nhn?timeframe=day&count=6000&requestType=0&symbol=148070)

| 분배락 전 거래일 → 분배락일 | Yahoo 종가 수익률 | Yahoo 조정종가 수익률 | 네이버 Close 전일 → 당일 |
|---|---:|---:|---:|
| KODEX 200 · 2026-04-28 → 04-29 | +0.343% | +0.789% | 99,911 → 100,699원 |
| KIWOOM 국고채10년(구 KOSEF) · 2025-12-26 → 12-29 | −3.013% | +0.314% | 109,090 → 109,430원 |

삼성자산운용 공시의 4월 분배금은 좌당 446원이다. 국고채 ETF 사례에서는 보통 종가만 쓰면 분배락일에 약 3% 손실로 잡힌다. 위 수익률은 캐시의 각 열에서 직접 계산했다. 두 종목의 **2011년 이후 모든 분배금이 빠짐없이 반영됐는지는 미확인**이다. 조정종가 수준은 이후 분배에 따라 과거까지 개정될 수 있다. 원천 종가와 조정종가를 같은 CSV에 보관하며 조정종가에 분배금을 다시 더하지 않는다. [삼성자산운용 분배금 공시](https://www.samsungfund.com/etf/lounge/notice-view.do?no=75493) · [키움투자자산운용 상품·분배금](https://www.kiwoometf.com/service/etf/KO02010200M?gcode=148070) · [069500 Yahoo 이력](https://finance.yahoo.com/quote/069500.KS/history/) · [148070 Yahoo 이력](https://finance.yahoo.com/quote/148070.KS/history/)

독립적으로 재구성하려면 분배락일의 좌당 현금 분배금 `D_t`와 분할 기준을 통일한 미조정 시장종가 `C_t`로 `(C_t + D_t) / C_prev − 1`을 구해 연결할 수 있다. 이는 세전 현금을 분배락일 종가에 재투자하는 가정이다. 실제 세금, 지급일, 재투자 가격에 따라 개인 수익률은 달라진다. 국내 주식의 다른 비교 기준인 KOSPI 200 TR은 구성종목 배당 재투자를 가정하며 ETF의 보수와 추적 차이는 별도로 남는다. [KRX 총수익지수 정의](https://index.krx.co.kr/contents/MKD/03/0306/03060600/MKD03060600.jsp)

## 미국 종가와 환율의 시점

FDR의 `USD/KRW`는 Yahoo `KRW=X`를 조회한다. 원천 초 단위 타임스탬프를 UTC 날짜로 정규화하면서 시각이 사라진다. Yahoo 응답의 거래소 시간대는 `Europe/London`이었다. 예를 들어 원천 일봉의 표지는 2024-01-05 00:00 UTC와 2024-06-09 23:00 UTC였다. 두 번째 표지는 한국 월요일 08:00이며 FDR 인덱스에는 일요일로 남는다. **일봉 Close의 정확한 고시·확정 시각과 개별 시가의 최초 배포 시각은 미확인**이다. [FDR 심볼 매핑·시간 변환](https://github.com/FinanceData/FinanceDataReader/blob/master/src/FinanceDataReader/yahoo/data.py) · [Yahoo USD/KRW 이력](https://finance.yahoo.com/quote/KRW%3DX/history/) · [Yahoo 타임스탬프 원 응답](https://query2.finance.yahoo.com/v8/finance/chart/KRW%3DX?period1=1704067200&period2=1718323200&interval=1d)

**평가 기준은 한국 장 마감 15:30이다.** 한국 평가일 `D`에 국내 ETF는 당일 조정종가를 쓴다. 미국 ETF는 미국 거래일이 `D`보다 이른 가장 최근 종가를 쓴다. 미국 정규장 16:00 ET는 한국에서 다음 날 05:00(미국 서머타임) 또는 06:00이다. 환율은 한국에서 `D`일 아침에 시작한 일봉의 **시가**를 쓴다. [NYSE 정규장 및 조기 폐장 시간](https://www.nyse.com/markets/hours-calendars)

`fx_start_kst`는 FDR 표기일 `L`과 그 다음 날의 런던 자정을 각각 `zoneinfo`로 UTC로 변환해 UTC 날짜가 `L`인 자정을 찾는다. BST에는 다음 날 런던 자정이 한국 08:00, GMT에는 표기 당일 런던 자정이 한국 09:00이다. 3월 전환 일요일에는 일요일과 월요일의 런던 자정이 같은 UTC 날짜에 속하므로 월요일 거래 봉을 택한다.

| 한국 평가일 | 채택한 환율 UTC 표기 | 한국 시작 시각 |
|---|---|---|
| 2024-03-29 금 | 03-29 금 | 03-29 09:00 |
| 2024-04-01 월 | 03-31 일 | 04-01 08:00 |
| 2024-10-25 금 | 10-24 목 | 10-25 08:00 |
| 2024-10-28 월 | 10-28 월 | 10-28 09:00 |

전날 미국 정규장 종가와 당일 환율 시가가 모두 있는 날의 관측 시차는 통상 3시간이다. 미국만 서머타임인 전환 주간에는 4시간이다. 월요일 평가는 금요일 미국 종가를, 미국 휴장 다음 날은 그 직전 종가를 사용할 수 있어 이보다 시차가 길어진다. 예를 들어 한국 2024-06-10(월)은 미국 06-07(금) 종가와 한국 06-10(월) 08:00 환율 시가를 곱한다.

## 달력, 결측, 수익률

- 국내 달력은 두 네이버 시계열의 이력이 겹치는 기간에 네이버에서 한 종목이라도 행이 있거나 Yahoo에서 한 종목이라도 유효 가격이 있는 날짜를 포함한다. 그 밖의 기간에는 기존 Yahoo 행 합집합을 보존한다. 2014-08-27 이전은 네이버로 거래 여부를 판정할 수 없다.
- 미국 세 ETF의 원천 날짜 합집합에서 최근 미국 거래일 `s`를 찾아 `1 ≤ D − s ≤ max_age_days`일 때 쓴다. 환율은 한국 시작일 `s` 기준으로 `0 ≤ D − s ≤ max_age_days`를 허용한다. 기본값은 4달력일이다. 당일 환율 봉이 없으면 기한 내 최근 봉을 사용한다. 두 시장 모두 최근 행의 명시적 NaN은 보존한다.
- `align_prices`의 `fresh`는 국내·환율 당일 또는 미국 전 달력일 가격, `carried`는 기한 내 더 오래된 가격, `missing`은 평가 불가 행이다. 원천 표의 결측 수는 공급자가 반환한 행 중 가격이 빈 횟수다. 평가 불가 행에는 상장 전과 이월 기한 초과도 포함된다.
- `return_panels`는 원화 비헤지와 현지통화 순서로 수익률을 반환한다. 미국 자산의 원화 평가가격은 `P_usd × FX`다. 현지통화 수익률은 환헤지 근사로 선물환 포인트와 롤 비용을 포함하지 않는다. 두 패널 모두 현금 환율 열을 투자자산에서 제외한다.
- 각 자산의 수익률은 **현재 가격 / 직전 유효 가격 − 1**이다. 당일 가격이 없거나 첫 가격이면 NaN이다. 미국 자산은 통화별 평가가격에서 각각 유효일을 찾으므로 환율 공백 뒤 원화 수익률에는 그 구간 전체의 달러 가격 및 환율 변동이 반영된다. 첫 유효 가격 이후 연속 결측이 `max_gap_rows`(기본 5평가행)를 넘으면 종목·날짜와 함께 예외를 낸다. 마지막까지 이어진 공백도 검사한다.

### 국내 공백일 판정과 보충 내역

2011-01-01 ~ 2026-11-18 스냅샷에서 FDR 기본 경로의 네이버 `Close`는 두 ETF 모두 2014-08-27부터 2,999행이었다. 아래 표의 거래·휴장 구분은 해당 기간 네이버 날짜와의 대조 결과다. Yahoo 행이 있으면서 두 가격이 모두 빈 29일, Yahoo 행 자체가 누락된 4거래일, 한 종목만 빈 2일을 구분했다.

| 연도 | 월-일 | Yahoo 상태 | 달력 판정과 처리 |
|---|---|---|---|
| 2013 | 08-01 | 국채만 결측 | 주식 가격으로 거래일 확인. 네이버 이력 전이므로 국채 수익률을 다음 유효일에 연결 |
| 2015 | 08-14 | 두 가격 결측 | 네이버 양쪽 모두 행이 없어 휴장일로 판정, 제외 |
| 2015 | 09-25 | 두 가격 결측 | 거래일, 두 종목 보충 |
| 2017 | 09-22, 12-20 | 두 행 누락 | 거래일 추가, 두 종목 보충 |
| 2018 | 02-05, 03-02, 03-05 | 두 가격 결측 | 거래일, 두 종목 보충 |
| 2019 | 01-08 | 두 가격 결측 | 거래일, 두 종목 보충 |
| 2020 | 06-19, 07-03 | 두 가격 결측 | 거래일, 두 종목 보충 |
| 2021 | 04-05 | 국채만 결측 | 거래일, 국채 보충 |
| 2022 | 01-03, 05-09 | 두 행 누락 | 거래일 추가, 두 종목 보충 |
| 2022 | 02-14, 05-02 | 두 가격 결측 | 거래일, 두 종목 보충 |
| 2023 | 05-18, 05-24, 07-03, 07-04, 07-05, 07-06, 07-11, 07-12, 07-13, 07-18 | 두 가격 결측 | 거래일, 두 종목 보충 |
| 2023 | 07-25, 07-27, 07-31, 08-01, 08-02 | 두 가격 결측 | 거래일, 국채만 보충. 주식은 수익률 대조 기준 초과 |
| 2024 | 01-18, 08-27, 10-30, 11-05 | 두 가격 결측 | 거래일, 두 종목 보충 |

**연결 기준.** 종목별로 공백 직전·직후의 두 Yahoo 가격을 고정한다. 두 출처에 공통 가격이 있는 날들을 기준으로 ① 직전 가격까지의 수익률, ② 공백 양끝 사이의 누적수익률, ③ 직후 가격부터 다음 공통 가격까지의 수익률을 비교한다. 세 구간의 절대 차이가 각각 **3bp(0.03%p)** 이내이고 공백일 네이버 가격이 모두 유효할 때 보충한다. 허용차는 원 단위 가격과 조정종가 사이의 작은 차이를 허용하기 위한 값이다. 이번 국내 주식 표본에서 인접 공통 관측 수익률 차이의 99번째 백분위수는 2.24bp였다. 공백 뒤의 가격까지 대조하므로 보충값은 사후 검증된 이력이다.

보충 가격은 `직전 Yahoo 조정종가 × (당일 네이버 Close / 직전 Yahoo 가격일의 네이버 Close)`다. Yahoo 가격이 돌아오는 날은 원래 조정종가를 사용한다. 국내 주식의 2023-07-26 → 07-28 공통 관측 수익률은 두 출처 간 차이가 21.67bp였다. 이 비교가 앞·중간·뒤 구간 중 하나에 걸린 세 공백(위 표의 5일)은 주식 수익률을 다음 유효 가격에서 연결했다. 2023-06-30 → 07-07은 검증을 통과해 07-03~06을 보충했고, 5개 일별 수익률을 복리로 연결한 결과는 Yahoo 양끝 가격비와 같은 **−1.9729%**였다.

출처는 `data/cache/<요청시작일>_<요청종료일>/domestic_sources.csv`에 평가일·종목별로 기록한다. `yahoo`는 Yahoo 조정종가, `naver`는 네이버 수익률로 연결한 가격, `missing`은 가격 결측이다.

## 원천 최초 유효일

연구 시작일로 잘라낸 첫 행과 공급원 자체의 이력 범위를 구별하기 위해 동일 FDR 심볼을 1980-01-02부터 별도로 조회했다. 아래는 채택 열에 실제 숫자가 있는 첫 날짜다. 상품 설정일과 다를 수 있다. 148070의 경우 운용사가 공시한 상장일과 일치한다. [키움투자자산운용 상장일](https://www.kiwoometf.com/service/etf/KO02010200M?gcode=148070)

| 키 | 원천 최초 유효일 |
|---|---|
| kr_equity | 2007-01-29 |
| kr_bond | 2011-10-20 |
| us_equity | 1993-01-29 |
| us_bond | 2002-07-30 |
| gold | 2004-11-18 |
| usdkrw | 2003-12-01 |

## 재현 방법

저장소 루트에서 Python 3.12로 `.venv`를 만든 뒤 아래 명령을 실행한다. 임시 파일도 저장소 안에 두도록 현재 PowerShell 세션의 경로를 지정한다.

```powershell
$env:TEMP = Join-Path $PWD '.venv\tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
.\.venv\Scripts\python.exe -m pip install --no-cache-dir --disable-pip-version-check -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-cache-dir --disable-pip-version-check --no-build-isolation --no-deps -e .
.\.venv\Scripts\python.exe scripts/fetch_data.py --start 2011-01-01 --end 2026-11-18
.\.venv\Scripts\python.exe -m pytest -q --basetemp (Join-Path $env:TEMP ([guid]::NewGuid().ToString('N')))
```

종료일을 생략하면 UTC 기준으로 전날까지 요청한다. 원천 CSV는 `data/raw/<원천조회시작일>_<원천조회종료일>/<자산 키>.csv`에 있다. 요청 첫날이 BST이면 첫날 08:00의 환율 시가를 포함하도록 환율의 원천조회시작일만 하루 앞당긴다. 네이버 보조 시세는 국내 ETF와 같은 폴더의 `kr_equity_naver.csv`, `kr_bond_naver.csv`다. 같은 기간은 캐시를 읽고 `--force`는 그 기간 전체를 다시 받는다. 서로 다른 조회 시점의 배당 조정계수를 이어 붙이지 않기 위해 기간이 달라지면 새 스냅샷을 만든다. 수익률 공백 상한은 `--max-gap-rows`로 조정한다.

## 실제 fetch_data 실행 결과

2026-11-19 KST에 기본 옵션으로 수집했다. 요청 기간은 2011-01-01 ~ 2026-11-18이다.

| 자산 | FDR 심볼 | 가격 열 | 첫 유효일 | 마지막 유효일 | 원천 행 | 가격 결측 |
|---|---|---|---|---|---:|---:|
| kr_equity | YAHOO:069500.KS | Adj Close | 2011-01-03 | 2026-11-18 | 3900 | 29 |
| kr_bond | YAHOO:148070.KS | Adj Close | 2011-10-20 | 2026-11-18 | 3703 | 31 |
| us_equity | YAHOO:SPY | Adj Close | 2011-01-03 | 2026-11-18 | 3994 | 0 |
| us_bond | YAHOO:IEF | Adj Close | 2011-01-03 | 2026-11-18 | 3994 | 0 |
| gold | YAHOO:GLD | Adj Close | 2011-01-03 | 2026-11-18 | 3994 | 0 |
| usdkrw | USD/KRW | Open | 2011-01-03 | 2026-11-18 | 4143 | 11 |

한국 평가일은 3,903행이다. 기존 3,900행에서 네이버로 확인한 거래일 4일을 추가하고 휴장일 1일을 제외했다.

| 자산 | fresh | carried | missing |
|---|---:|---:|---:|
| kr_equity | 3898 | 0 | 5 |
| kr_bond | 3705 | 0 | 198 |
| us_equity | 3013 | 888 | 2 |
| us_bond | 3013 | 888 | 2 |
| gold | 3013 | 888 | 2 |
| usdkrw | 3895 | 0 | 8 |

`STUDY_START`인 **2011-10-21**은 국고채 ETF의 첫 가격 다음 거래일이며 다섯 자산의 원화 수익률이 처음 갖춰진 날이다. 이날부터 2026-11-18까지 평가일 3,705행 중 **14행**에 원화 수익률 NaN이 하나 이상 남았고, **3,691행**은 다섯 수익률이 모두 유효했다. 직전 유효 가격까지 공백을 가로지른 수익률이 있는 날은 **11일**이다. 네이버 보충은 **33일, 종목·날짜 60건**으로 국내 주식 27건, 국채 33건이다.

## 2026년 가격 변동 외부 확인

2026-11-19에 Exa로 6회 검색했다. 우리 값은 고정 원자료의 현지 거래일 기준이다. KODEX 200의 가격 대조에는 거래소에서 체결된 종가(`Close`, 원/주)를, 백테스트의 일별 등락률과 낙폭에는 조정종가(`Adj Close`)를 썼다. GLD는 미국 거래일의 정규장 종가(달러/주)다. Yahoo와 네이버 시세의 상호 일치는 독립 확인에서 제외했다.

| 날짜 | 종목 | 우리 데이터 | 외부 출처 값 | 일치 여부 | 출처 URL |
|---|---|---|---|---|---|
| 2026-06-22 | KODEX 200 | 종가 148,355원, 조정종가 147,841.52원 | 11월 18일 기준 최근 400거래일 최고 종가 148,355원. 고점 날짜 미표기 | 고점 금액 일치, 6월 22일 여부 미확인 | [ETF로](https://etfro.com/etf/069500) |
| 2026-06-30 | KODEX 200 | 종가 138,580원 | 6월 말 종가 138,580원 | 일치 | [Atlantis 월말 시세 · 원천 KRX](https://atlantisdatasolutions.com/v1/kr/etfs/069500/prices) |
| 2026-07-28 | KODEX 200 | 종가 95,675원, −11.19% | 코스피 종합지수 −10.84%, ETF 당일 종가·등락률 미확인 | 미확인 | [연합인포맥스 마감 수치](https://news.einfomax.co.kr/news/articleView.html?idxno=4428048) |
| 2026-07-30 | KODEX 200 | 종가 87,635원 | 7월 31일자 마감 자료의 전일 종가 87,635원 | 일치 | [INVEST STORY 마감 자료](https://investstory.co.kr/newsletters/2026-07-31-close.html) |
| 2026-07-31 | KODEX 200 | 종가 108,820원, +24.17% | 종가 108,820원, 전일 대비 +24.17%. 공시 iNAV 105,163.28원 | 종가·등락률 일치 | [운용사 괴리율 공시 재게시](https://www.thinkpool.com/item/069500/disclosures/all/567447) · [당일·전일 종가](https://investstory.co.kr/newsletters/2026-07-31-close.html) |
| 2026-08-03 | KODEX 200 | 종가 99,105원, −8.93% | 당일 ETF 종가·등락률 미확인. 이날 게시된 공시의 가격 기준일은 7월 31일 | 미확인 | [8월 3일 공시](https://www.thinkpool.com/item/069500/disclosures/all/567447) |
| 2026-11-17 | KODEX 200 | 종가 77,780원 | 77,780원 | 일치 | [Investing.com 일별 종가](https://kr.investing.com/etfs/samsung-kodex-kospi-200-securities-historical-data) |
| 2026-11-18 | KODEX 200 | 종가 79,400원 | 79,400원 | 일치 | [Atlantis · 원천 KRX](https://atlantisdatasolutions.com/v1/kr/etfs/069500/prices) · [Investing.com](https://kr.investing.com/etfs/samsung-kodex-kospi-200-securities-historical-data) |
| 2026-02-27 | GLD | $483.75 | 정규장 $483.75 | 일치 | [CNBC · NYSE Arca](https://www.cnbc.com/quotes/%20GLD) |
| 2026-11-18 | GLD | $341.19 | 정규장 $341.19 | 일치 | [Financial Times 일별 종가](https://markets.ft.com/data/etfs/tearsheet/historical?s=GLD%3APCQ%3AUSD) · [CNBC](https://www.cnbc.com/quotes/GLD) |

**7월 31일의 +24.17%는 실제 종가 간 상승률이다.** 108,820 ÷ 87,635 − 1 = +24.17%다. 삼성자산운용은 장 마감 동시호가에서 ETF가 iNAV보다 3.47% 높게 체결됐다고 공시했다. 당일 오전 시장 전체에 발동된 매수 사이드카는 프로그램 매수호가의 효력을 5분간 정지했다. 운용사 월간 자료에는 7월 31일 기준 분배금 183원이 기재돼 있다. 조사한 자료에서 해당 ETF의 분할이나 종가 오류를 뒷받침하는 기록은 찾지 못했다. [운용사 괴리율 공시](https://spn.stockplus.com/news/api/v1/disclosure_views/koscom/493416) · [삼성자산운용 7월 자료](https://www.samsungfund.com/sheet/20260805/2ETF01_20260731.pdf) · [연합뉴스 당일 마감 보도](https://www.yna.co.kr/view/AKR20260731053751008)

우리 조정종가 기준 KODEX 200의 6월 22일~11월 17일 낙폭은 −47.39%다. 외부 자료에서 고점의 날짜와 당시 조정종가를 함께 특정하지 못해 이 낙폭의 독립 검증은 **미확인**이다. GLD의 2월 27일~11월 18일 달러 종가 변화율은 양쪽 모두 **−29.47%**다. [ETF로](https://etfro.com/etf/069500) · [CNBC](https://www.cnbc.com/quotes/%20GLD) · [Financial Times](https://markets.ft.com/data/etfs/tearsheet/historical?s=GLD%3APCQ%3AUSD)

별도로 증권플러스의 연도 없는 일별 표는 77,780원을 11.16, 79,400원을 11.17로 표시했다. 우리 원자료와 위의 날짜별 출처보다 표시일이 하루 이르다. 표시 차이의 원인은 미확인이다. [증권플러스 일별 시세](https://www.stockplus.com/m/stocks/KOREA-A069500/quotations/daily)
