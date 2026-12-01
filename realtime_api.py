import pandas as pd
import requests
import xml.etree.ElementTree as ET
from urllib.parse import quote

PLACES = {
    '홍대': '홍대 관광특구',
    '성수': '성수카페거리',
    '강남': '강남역',
    '명동': '명동 관광특구',
    '여의도': '여의도'
}


def _api_message(root):
    """서울시 API가 돌려준 결과 코드·메시지 꺼내기 (키 오류 등)"""
    result = root.find('.//RESULT')
    if result is None:
        return None
    texts = [child.text.strip() for child in result if child.text and child.text.strip()]
    return ' / '.join(texts) if texts else None


def get_realtime_data(api_key):

    results = []

    for place, area in PLACES.items():

        url = (
            f"http://openapi.seoul.go.kr:8088/"
            f"{api_key}/xml/citydata_ppltn/1/5/{quote(area)}"
        )

        row = {
            'place': place,
            'area_name': area,
            'congestion': '조회 실패',
            'population_min': None,
            'population_max': None,
            'updated_at': None,
            'error': None,            # 추가: 실패 이유
        }

        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            root = ET.fromstring(response.content)

            congestion = root.findtext('.//AREA_CONGEST_LVL')
            if not congestion:
                msg = _api_message(root)
                raise ValueError(f"혼잡도 정보 없음 ({msg})" if msg else "혼잡도 정보 없음")

            row.update({
                'congestion': congestion,
                'population_min': int(root.findtext('.//AREA_PPLTN_MIN')),
                'population_max': int(root.findtext('.//AREA_PPLTN_MAX')),
                'updated_at': root.findtext('.//PPLTN_TIME'),
            })

        except requests.exceptions.Timeout:
            row['error'] = '응답 시간 초과 (30초)'
        except requests.exceptions.ConnectionError:
            row['error'] = '서버 연결 실패 (인터넷·방화벽 확인)'
        except requests.exceptions.HTTPError as e:
            row['error'] = f'HTTP 오류 {e.response.status_code}'
        except ET.ParseError:
            row['error'] = '응답이 XML 형식이 아님'
        except (TypeError, ValueError) as e:
            row['error'] = str(e)
        except Exception as e:
            row['error'] = f'{type(e).__name__}: {e}'

        results.append(row)

    return pd.DataFrame(results)
