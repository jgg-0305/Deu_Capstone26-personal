"""제조사별 포트 대신 ONVIF 표준 응답으로 영상 경로를 선택하는지 검증한다."""

from ipaddress import ip_address
from unittest import TestCase
from unittest.mock import Mock, patch
from xml.etree.ElementTree import fromstring

from backend.onvif import DEVICE, MEDIA, MEDIA2, OnvifError, discover


class OnvifDiscoveryTests(TestCase):
    def test_profiles_and_selected_uri_for_both_media_versions(self):
        address = ip_address("192.0.2.10")
        for namespace, service, setup in ((MEDIA, "media", "<tt:Protocol>RTSP"),
                                          (MEDIA2, "media2", "<t:Protocol>RTSP")):
            with self.subTest(service=service), patch("backend.onvif.soap") as soap:
                services = fromstring(f"<Response><Service><Namespace>{namespace}</Namespace>"
                                      f"<XAddr>http://{address}:2020/mediacamera</XAddr></Service></Response>")
                profiles = fromstring('<Response><Profiles token="main"><Name>Main</Name>'
                                      '<Encoder><Resolution><Width>1920</Width><Height>1080</Height>'
                                      '</Resolution></Encoder></Profiles><Profiles token="sub"><Name>Sub</Name>'
                                      '</Profiles></Response>')
                stream = fromstring(f"<Response><Uri>rtsp://{address}:554/live/sub</Uri></Response>")
                soap.side_effect = [services, profiles, services, profiles, stream]
                args = Mock(), address, (80, 2020), 2020, "user", "password"
                self.assertEqual(discover(*args, None)[0],
                                 {"service": service, "token": "main", "name": "Main", "width": "1920", "height": "1080"})
                self.assertEqual(discover(*args, (namespace, "sub")), f"rtsp://{address}:554/live/sub")
                self.assertEqual(soap.call_args.args[1:4],
                                 (f"http://{address}:2020/mediacamera", namespace, "GetStreamUri"))
                self.assertIn(setup, soap.call_args.args[4])
                self.assertIn("<t:ProfileToken>sub</t:ProfileToken>", soap.call_args.args[4])

    def test_foreign_media_endpoint_is_not_contacted(self):
        service = fromstring(f"<Response><Service><Namespace>{MEDIA}</Namespace>"
                             "<XAddr>http://192.0.2.11:2020/onvif/media</XAddr></Service></Response>")
        with patch("backend.onvif.soap", return_value=service) as soap:
            with self.assertRaisesRegex(OnvifError, "영상 프로필"):
                discover(Mock(), ip_address("192.0.2.10"), (2020,), None, "user", "secret", None)
        self.assertEqual(soap.call_count, 1)
        self.assertEqual(soap.call_args.args[2], DEVICE)
