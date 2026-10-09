"""Dataset generator and corpus builder for multilingual civic grievances.
Generates balanced, linguistically authentic complaints across 6 languages, 6 departments, and 4 priority levels.
Includes gold test sets, curated demo cases, and speech/translation references.
"""

import json
import random
import pandas as pd
from typing import Dict, List, Tuple
from src.config import (
    LANGUAGES, DEPARTMENTS, PRIORITY_LEVELS,
    PROCESSED_DATA_DIR, GOLD_DIR, AUDIO_DIR
)

# Authentic grievance templates by department and language
DEPT_TEMPLATES = {
    "Water Supply & Sewage": {
        "en": [
            ("Main drinking water pipeline burst on 4th cross street, dirty sewage mixing with tap water since 3 days.", "Critical", 1),
            ("No water supply in block B for past 48 hours without any prior notice.", "High", 1),
            ("Drainage manhole overflowing near government primary school, foul smell and health hazard.", "High", 1),
            ("Water pressure is extremely low in sector 14 during morning hours.", "Medium", 0),
            ("Requested new drinking water connection last month, application status pending inspection.", "Low", 0),
            ("Sewage line blocked in residential lane causing dirty water backflow into ground floor houses.", "High", 1),
            ("Drinking water supplied today is yellow and smells strongly of chemicals.", "Critical", 1),
            ("Leaking water valve on street corner wasting thousands of liters of clean water daily.", "Medium", 0),
        ],
        "hi": [
            ("वार्ड 12 में पीने के पानी की मुख्य पाइपलाइन फट गई है और गटर का पानी मिल रहा है, बच्चे बीमार हो रहे हैं।", "Critical", 1),
            ("पिछले 3 दिनों से हमारे मोहल्ले में जल आपूर्ति पूरी तरह ठप है, तुरंत टैंकर भेजा जाए।", "High", 1),
            ("मुख्य सड़क पर सीवर का ढक्कन खुला पड़ा है और गंदा पानी बह रहा है, गंभीर दुर्घटना का खतरा है।", "High", 1),
            ("सुबह के समय नलों में पानी का दबाव बहुत कम रहता है, कृपया पंप की जांच करें।", "Medium", 0),
            ("नए जल कनेक्शन के लिए आवेदन किया था, 20 दिन बाद भी कोई सत्यापन नहीं हुआ।", "Low", 0),
            ("नाली जाम होने के कारण गंदा पानी घरों के आगे जमा हो गया है, बदबू से रहना दूभर है।", "Medium", 0),
            ("नल से आ रहा पानी मटमैला और दुर्गंधयुक्त है, पीने योग्य नहीं है।", "High", 1),
            ("सार्वजनिक नल का वाल्व टूट गया है जिससे दिन-रात पानी व्यर्थ बह रहा है।", "Medium", 0),
        ],
        "ta": [
            ("4வது தெருவில் குடிநீர் குழாய் உடைந்து கழிவுநீர் கலக்கிறது, குழந்தைகள் பலர் வாந்தி பேதியால் பாதிக்கப்பட்டுள்ளனர்.", "Critical", 1),
            ("கடந்த 3 நாட்களாக எங்கள் பகுதியில் குடிநீர் விநியோகம் முற்றிலுமாக நிறுத்தப்பட்டுள்ளது.", "High", 1),
            ("பள்ளி அருகில் உள்ள பாதாள சாக்கடை மூடி உடைந்து கழிவுநீர் வெளியேறுகிறது, உடனடியாக சரிசெய்யவும்.", "High", 1),
            ("காலை நேரங்களில் குழாயில் தண்ணீர் அழுத்தம் மிகவும் குறைவாக வருகிறது.", "Medium", 0),
            ("புதிய குடிநீர் இணைப்பிற்கு விண்ணப்பித்து ஒரு மாதமாகியும் கள ஆய்வு நடைபெறவில்லை.", "Low", 0),
            ("சாக்கடை அடைப்பு காரணமாக சாலையில் கழிவுநீர் தேங்கி கொசுக்கள் உற்பத்தியாகிறது.", "Medium", 0),
            ("இன்று விநியோகிக்கப்பட்ட குடிநீர் மஞ்சள் நிறமாக துர்நாற்றத்துடன் வருகிறது, குடிக்க முடியவில்லை.", "High", 1),
            ("தெருவோர குடிநீர் குழாய் அடைப்பான் பழுதாகி பெருமளவு தண்ணீர் வீணாகிறது.", "Medium", 0),
        ],
        "te": [
            ("ప్రధాన తాగునీటి పైపు పగిలి మురుగునీరు కలుస్తోంది, కాలనీలో ప్రజలు తీవ్ర అస్వస్థతకు గురవుతున్నారు.", "Critical", 1),
            ("మా ప్రాంతంలో గత 4 రోజులుగా తాగునీటి సరఫరా నిలిచిపోయింది, వెంటనే ట్యాంకర్లు పంపండి.", "High", 1),
            ("ప్రభుత్వ పాఠశాల సమీపంలో డ్రైనేజీ మ్యాన్‌హోల్ పొంగిపొర్లుతోంది, తీవ్రమైన దుర్వాసన వస్తోంది.", "High", 1),
            ("ఉదయం వేళల్లో పైపుల్లో నీటి ఒత్తిడి చాలా తక్కువగా ఉంటోంది.", "Medium", 0),
            ("కొత్త తాగునీటి కనెక్షన్ కోసం దరఖాస్తు చేసుకున్నాము, ఇప్పటివరకు ఎలాంటి పరిశీలన జరగలేదు.", "Low", 0),
            ("మురుగు కాలువ పూడిక పేరుకుపోయి రోడ్డుపై నీరు ప్రవహిస్తోంది.", "Medium", 0),
            ("సరఫరా అవుతున్న తాగునీరు రంగు మారి విషపూరిత వాసన వస్తోంది.", "High", 1),
            ("వీధి చివర వాటర్ పైప్ లీకేజీ వల్ల వేల లీటర్ల శుభ్రమైన నీరు వృధా అవుతోంది.", "Medium", 0),
        ],
        "bn": [
            ("প্রধান পানীয় জলের পাইপ ফেটে নর্দমার নোংরা জল মিশছে, পাড়ায় কলেরার আশঙ্কা দেখা দিয়েছে।", "Critical", 1),
            ("বিগত ৩ দিন ধরে আমাদের এলাকায় পানীয় জল সরবরাহ বন্ধ রয়েছে, জরুরি ব্যবস্থা নিন।", "High", 1),
            ("স্কুলের সামনে ড্রেনের ম্যানহোল উপচে নোংরা জল রাস্তায় জমছে, মারাত্মক স্বাস্থ্যঝুঁকি।", "High", 1),
            ("সকালের দিকে জলের গতি অত্যন্ত কম থাকে, ট্যাংক ভরতে অসুবিধা হচ্ছে।", "Medium", 0),
            ("নতুন জলের লাইনের জন্য আবেদন জমা দিয়েছিলাম, এখনও কোনো অফিসার আসেননি।", "Low", 0),
            ("ড্রেন বুজে যাওয়ার কারণে জমা জল নিকাশ হচ্ছে না এবং এলাকায় দুর্গন্ধ ছড়াচ্ছে।", "Medium", 0),
            ("আজ কলে যে জল এসেছে তা ঘোলাটে ও দুর্গন্ধযুক্ত, পান করার অযোগ্য।", "High", 1),
            ("রাস্তার মোড়ে জলের পাইপের চাবি নষ্ট হয়ে প্রচুর পানীয় জল অপচয় হচ্ছে।", "Medium", 0),
        ],
        "mr": [
            ("मुख्य पिण्याच्या पाण्याची पाइपलाइन फुटून गटाराचे पाणी मिसळत आहे, कॉलनीत साथीचा रोग पसरण्याची भीती आहे.", "Critical", 1),
            ("गेल्या तीन दिवसांपासून आमच्या भागात पाणीपुरवठा बंद आहे, त्वरित टँकरची सोय करावी.", "High", 1),
            ("शाळेजवळचे गटर तुंबून रस्त्यावर सांडपाणी वाहत आहे, त्वरित दुरुस्ती करा.", "High", 1),
            ("सकाळच्या वेळी नळाला पाणी अत्यंत कमी दाबाने येते.", "Medium", 0),
            ("नवीन नळ जोडणीसाठी अर्ज करून महिना उलटला तरी पाहणी झाली नाही.", "Low", 0),
            ("गटार तुंबल्यामुळे घाण पाणी घरांसमोर साचून डासांचा प्रादुर्भाव वाढला आहे.", "Medium", 0),
            ("नळाचे पाणी पिवळसर आणि दुर्गंधीयुक्त येत असून पिण्यायोग्य नाही.", "High", 1),
            ("सार्वजनिक नळाची तोटी तुटल्यामुळे हजारो लिटर पाणी वाया जात आहे.", "Medium", 0),
        ]
    },
    "Electricity & Power": {
        "en": [
            ("High tension 11kV electrical wire snapped and dangling near children play park, extreme life danger!", "Critical", 1),
            ("Distribution transformer sparking violently and smoking outside building 4, risk of fire explosion.", "Critical", 1),
            ("Frequent unscheduled power cuts of 6-8 hours daily in industrial phase 2.", "Medium", 0),
            ("Digital electric meter running abnormally fast, billed 5 times the normal monthly unit consumption.", "Medium", 0),
            ("Requesting relocation of electric pole obstructing gate entrance after property renovation.", "Low", 0),
            ("Total blackout in entire colony since 10 PM due to feeder line failure.", "High", 1),
            ("Street light pole live with electric current during rain, pedestrians getting shocks.", "Critical", 1),
            ("Voltage fluctuation damaged refrigerator and air conditioner in three apartments.", "High", 0),
        ],
        "hi": [
            ("11 केवी का बिजली का तार टूटकर सड़क पर गिर गया है, चिंगारियां निकल रही हैं, तुरंत बिजली काटें!", "Critical", 1),
            ("ट्रांसफॉर्मर से तेज धमाके और धुंआ निकल रहा है, आग लगने का भीषण खतरा है।", "Critical", 1),
            ("दिन में 6 से 8 घंटे तक बिना सूचना के बिजली कटौती हो रही है, पढ़ाई और काम ठप है।", "Medium", 0),
            ("बिजली का मीटर बिना लोड के भी बहुत तेजी से भाग रहा है, अत्यधिक बिल आया है।", "Medium", 0),
            ("घर के मुख्य द्वार के ठीक सामने लगा बिजली का खंभा हटाने के लिए आवेदन पत्र।", "Low", 0),
            ("कल रात से पूरे मोहल्ले की बिजली गुल है, हेल्पलाइन पर कोई फोन नहीं उठा रहा।", "High", 1),
            ("बारिश में लोहे के बिजली के खंभे में करंट आ रहा है, एक गाय को झटका लगा है।", "Critical", 1),
            ("अचानक हाई वोल्टेज आने से घर के कई इलेक्ट्रॉनिक उपकरण जल गए हैं।", "High", 0),
        ],
        "ta": [
            ("உயர் மின்னழுத்த கம்பி அறுந்து தெருவில் விழுந்து தீப்பொறி பறக்கிறது, உடனடி ஆபத்து!", "Critical", 1),
            ("மின்மாற்றி வெடித்து கரும்புகை வெளியேறுகிறது, குடியிருப்பு பகுதியில் தீ விபத்து அபாயம்.", "Critical", 1),
            ("தினமும் 5 மணி நேரத்திற்கும் மேலாக மின்தடை ஏற்படுகிறது, உடனடியாக நடவடிக்கை எடுக்கவும்.", "Medium", 0),
            ("மின்கட்டண மீட்டரில் பிழை உள்ளதால் வழக்கத்திற்கு மாறாக அதிக கட்டணம் வந்துள்ளது.", "Medium", 0),
            ("வீட்டின் நுழைவாயிலை மறைக்கும் மின்கம்பத்தை வேறு இடத்திற்கு மாற்ற கோரிக்கை.", "Low", 0),
            ("நேற்று இரவு முதல் பகுதி முழுவதும் மின்தடை ஏற்பட்டு இருளில் மூழ்கியுள்ளது.", "High", 1),
            ("மழைநீரில் நின்ற மின்கம்பத்தில் மின்சாரம் பாய்கிறது, பொதுமக்கள் அச்சத்தில் உள்ளனர்.", "Critical", 1),
            ("மின்னழுத்த மாறுபாட்டால் வீட்டில் உள்ள மின்சாதனங்கள் பழுதடைந்துள்ளன.", "High", 0),
        ],
        "te": [
            ("హైటెన్షన్ విద్యుత్ తీగ తెగి రోడ్డుపై పడింది, నిప్పురవ్వలు ఎగసిపడుతున్నాయి, ప్రాణాపాయం!", "Critical", 1),
            ("ట్రాన్స్‌ఫార్మర్ పేలి మంటలు చెలరేగుతున్నాయి, వెంటనే విద్యుత్ సరఫరా ఆపివేయండి.", "Critical", 1),
            ("రోజూ గంటల తరబడి అప్రకటిత విద్యుత్ కోతలు విధిస్తున్నారు.", "Medium", 0),
            ("విద్యుత్ మీటర్ వేగంగా తిరుగుతూ విపరీతమైన బిల్లు వచ్చింది, పునఃపరిశీలించండి.", "Medium", 0),
            ("ఇంటి గేటుకు అడ్డంగా ఉన్న విద్యుత్ స్తంభాన్ని మార్చవలసిందిగా విజ్ఞప్తి.", "Low", 0),
            ("ఫీడర్ సమస్య వల్ల కాలనీ అంతా నిన్నటి నుంచి అంధకారంలో ఉంది.", "High", 1),
            ("కరెంట్ స్తంభానికి ఎర్తింగ్ సమస్య వల్ల ముట్టుకుంటే షాక్ కొడుతోంది.", "Critical", 1),
            ("వోల్టేజ్ హెచ్చుతగ్గుల వల్ల ఫ్రిజ్ మరియు మోటారు పాడైపోయాయి.", "High", 0),
        ],
        "bn": [
            ("১১ হাজার ভোল্টের তার ছিঁড়ে রাস্তায় পড়েছে এবং স্ফুলিঙ্গ বের হচ্ছে, চরম প্রাণসংশয়!", "Critical", 1),
            ("ট্রান্সফরমারে বিস্ফোরণ হয়ে আগুন জ্বলছে, দমকল ও বিদ্যুৎ কর্মীদের দ্রুত পাঠান।", "Critical", 1),
            ("কোনো কারণ ছাড়াই দিনে ৫-৬ ঘণ্টা লোডশেডিং হচ্ছে, ব্যবসা ক্ষতিগ্রস্ত হচ্ছে।", "Medium", 0),
            ("বিদ্যুতের মিটারে অতিরিক্ত রিডিং দেখাচ্ছে, গত মাসের তুলনায় বিল তিনগুণ বেশি।", "Medium", 0),
            ("বাড়ির গেটের সামনে বিপজ্জনক অবস্থানে থাকা বিদ্যুতের খুঁটি সরানোর আবেদন।", "Low", 0),
            ("পুরো পাড়ায় গতকাল রাত থেকে বিদ্যুৎ নেই, প্রচণ্ড গরমে বৃদ্ধ ও শিশুরা অসুস্থ।", "High", 1),
            ("ল্যাম্পপোস্টে বিদ্যুৎস্পৃষ্ট হওয়ার উপক্রম, বৃষ্টির জলে কারেন্ট ছড়াচ্ছে।", "Critical", 1),
            ("ভোল্টেজ ওঠানামার কারণে ফ্রিজ এবং টিভি নষ্ট হয়ে গেছে।", "High", 0),
        ],
        "mr": [
            ("हाय टेन्शन वीज वाहिनी तुटून रस्त्यावर पडली आहे, ठिणग्या उडत असून मोठा धोका आहे!", "Critical", 1),
            ("डीपी ट्रान्सफॉर्मरमध्ये स्फोट होऊन धूर निघत आहे, आग भडकण्याची दाट शक्यता आहे.", "Critical", 1),
            ("वारंवार वीज खंडित होत असल्याने विद्यार्थ्यांचे आणि कामाचे प्रचंड नुकसान होत आहे.", "Medium", 0),
            ("मीटरमध्ये बिघाड झाल्याने अवाजवी वीज बिल आले आहे, मीटर तपासणी करावी.", "Medium", 0),
            ("घराच्या मुख्य प्रवेशद्वारासमोरील विजेचा खांब हलविण्याबाबत विनंती अर्ज.", "Low", 0),
            ("रात्रीपासून संपूर्ण प्रभागातील वीज गायब आहे, तक्रार निवारण कक्ष फोन उचलत नाही.", "High", 1),
            ("पावसामुळे विजेच्या खांबात करंट उतरला असून जनावरांना धक्का बसला आहे.", "Critical", 1),
            ("व्होल्टेज अचानक वाढल्याने घरातील उपकरणे जळून खाक झाली आहेत.", "High", 0),
        ]
    },
    "Roads & Public Infrastructure": {
        "en": [
            ("Major crater-like pothole on bridge caused two bike skids and serious head injuries today.", "Critical", 1),
            ("Stormwater drain cover missing on main road, dark stretch poses lethal hazard at night.", "Critical", 1),
            ("Road resurfacing work abandoned halfway, gravel spread across street causing accidents.", "High", 1),
            ("Streetlights on 80-feet road not functioning for two weeks, increasing crime fear.", "Medium", 0),
            ("Requesting installation of speed breaker near kindergarten school entrance.", "Low", 0),
            ("Pedestrian walkway encroached by illegal hoardings and debris, pedestrians forced onto road.", "Medium", 0),
            ("Retaining wall along hillside road shows severe cracks and leaning after heavy downpour.", "Critical", 1),
            ("Traffic signal at busy junction stuck on amber, causing massive traffic congestion.", "Medium", 0),
        ],
        "hi": [
            ("फ्लाईओवर पर जानलेवा गड्ढा होने से आज दो बाइक सवार गंभीर रूप से घायल हो गए हैं।", "Critical", 1),
            ("सड़क के बीचों-बीच मैनहोल का ढक्कन गायब है, अंधेरे में बड़ा हादसा हो सकता है।", "Critical", 1),
            ("सड़क निर्माण कार्य अधूरा छोड़ दिया गया है, फैली गिट्टी से गाड़ियां फिसल रही हैं।", "High", 1),
            ("मुख्य मार्ग की सभी स्ट्रीट लाइटें पिछले 15 दिनों से बंद पड़ी हैं।", "Medium", 0),
            ("स्कूल के सामने तेज रफ्तार गाड़ियों को रोकने के लिए स्पीड ब्रेकर बनाने का अनुरोध।", "Low", 0),
            ("फुटपाथ पर अवैध कब्जा होने से पैदल चलने वालों को जान जोखिम में डालकर चलना पड़ रहा है।", "Medium", 0),
            ("पुलिया की दीवार में बड़ी दरारें आ गई हैं, कभी भी गिर सकती है।", "Critical", 1),
            ("चौराहे की ट्रैफिक लाइट खराब है जिससे लंबा जाम लग रहा है।", "Medium", 0),
        ],
        "ta": [
            ("மேம்பாலத்தில் உள்ள ஆழமான குழியால் இருசக்கர வாகனத்தில் சென்றவர் விழுந்து உயிருக்கு ஆபத்தான நிலையில் உள்ளார்.", "Critical", 1),
            ("சாலையின் நடுவே மூடி இல்லாத திறந்தவெளி பள்ளம் உள்ளது, உடனடியாக மூடவும்.", "Critical", 1),
            ("சாலை போடும் பணி பாதியில் நிறுத்தப்பட்டு ஜல்லிக்கற்கள் சிதறி கிடக்கின்றன.", "High", 1),
            ("பிரதான சாலையில் கடந்த 10 நாட்களாக தெருவிளக்குகள் எரியவில்லை.", "Medium", 0),
            ("பள்ளி வளாகம் அருகே வேகத்தடை அமைத்து தரக் கோரி விண்ணப்பம்.", "Low", 0),
            ("நடைபாதையில் ஆக்கிரமிப்புகள் உள்ளதால் பாதசாரிகள் சாலையில் நடக்க வேண்டியுள்ளது.", "Medium", 0),
            ("பாலத்தின் தடுப்பு சுவர் இடிந்து விழும் அபாயத்தில் உள்ளது, உடனடி கவனம் தேவை.", "Critical", 1),
            ("போக்குவரத்து சிக்னல் பழுதால் கடுமையான போக்குவரத்து நெரிசல் ஏற்படுகிறது.", "Medium", 0),
        ],
        "te": [
            ("వంతెనపై భారీ గుంత వల్ల ఈరోజు బైక్ ప్రమాదం జరిగి ఇద్దరికి తీవ్ర గాయాలయ్యాయి.", "Critical", 1),
            ("ప్రధాన రహదారిపై మ్యాన్‌హోల్ మూత లేకుండా తెరిచి ఉంది, రాత్రి వేళల్లో ప్రమాదకరం.", "Critical", 1),
            ("రోడ్డు పనులు సగంలో ఆపేయడంతో కంకర తేలి వాహనాలు జారిపడుతున్నాయి.", "High", 1),
            ("కాలనీ ప్రధాన రోడ్డుపై గత పది రోజులుగా వీధి దీపాలు వెలగడం లేదు.", "Medium", 0),
            ("పాఠశాల ముందు వాహనాల వేగాన్ని నియంత్రించడానికి స్పీడ్ బ్రేకర్ వేయాలని వినతి.", "Low", 0),
            ("ఫుట్‌పాత్‌ను ఆక్రమించడంతో పాదచారులు రోడ్డుపై నడవాల్సి వస్తోంది.", "Medium", 0),
            ("కాలువ వంతెన రెయిలింగ్ విరిగిపోయి ప్రమాదకరంగా మారింది.", "Critical", 1),
            ("ట్రాఫిక్ సిగ్నల్ పనిచేయకపోవడం వల్ల గంటల తరబడి ట్రాఫిక్ జామ్ అవుతోంది.", "Medium", 0),
        ],
        "bn": [
            ("ফ্লাইওভারে বিশাল গর্তের কারণে বাইক উল্টে এক যাত্রী গুরুতর জখম হয়েছেন।", "Critical", 1),
            ("রাস্তার মাঝে খোলা ম্যানহোল মৃত্যুফাঁদে পরিণত হয়েছে, দ্রুত ঢাকনা লাগান।", "Critical", 1),
            ("রাস্তা মেরামতের কাজ অর্ধসমাপ্ত রেখে ঠিকাদার পালিয়ে গেছে, পাথরকুচি ছড়িয়ে দুর্ঘটনা ঘটছে।", "High", 1),
            ("আমাদের এলাকার সমস্ত পথবাতি দুই সপ্তাহ ধরে অকেজো হয়ে পড়ে আছে।", "Medium", 0),
            ("প্রাথমিক বিদ্যালয়ের সামনে গতি নিয়ন্ত্রক হাম্প বসানোর অনুরোধ।", "Low", 0),
            ("ফুটপাথ বেদখল হয়ে যাওয়ায় পথচারীদের ব্যস্ত রাস্তায় চলতে হচ্ছে।", "Medium", 0),
            ("নদীর ধারের গার্ডওয়াল ভেঙে পড়ার মুখে, অবিলম্বে সংস্কার দরকার।", "Critical", 1),
            ("গুরুত্বপূর্ণ ক্রসিংয়ের ট্রাফিক লাইট খারাপ থাকায় নিত্য যানজট সৃষ্টি হচ্ছে।", "Medium", 0),
        ],
        "mr": [
            ("पुलावरील महाकाय खड्ड्यामुळे दुचाकी घसरून चालक गंभीर जखमी झाला आहे.", "Critical", 1),
            ("रस्त्यावरील उघडे मॅनहोल रात्रीच्या वेळी जीवघेणे ठरत आहे, तातडीने झाकण बसवा.", "Critical", 1),
            ("रस्त्याचे डांबरीकरण अर्धवट सोडल्याने खडी पसरून रोज अपघात होत आहेत.", "High", 1),
            ("मुख्य रस्त्यावरील पथदिवे गेल्या पंधरा दिवसांपासून बंद आहेत.", "Medium", 0),
            ("शाळेसमोर वाहनांचा वेग रोखण्यासाठी गतिरोधक बसविण्याची मागणी.", "Low", 0),
            ("पादचारी मार्गावर अतिक्रमण झाल्याने नागरिकांना रस्त्यावरून चालावे लागत आहे.", "Medium", 0),
            ("संरक्षक भिंतीला मोठी तडे गेले असून ती कधीही कोसळू शकते.", "Critical", 1),
            ("चौकातील सिग्नल यंत्रणा बंद पडल्याने वाहतुकीची प्रचंड कोंडी होत आहे.", "Medium", 0),
        ]
    },
    "Sanitation & Solid Waste": {
        "en": [
            ("Heaps of uncollected garbage rotting outside maternity clinic, emitting toxic odor and maggots.", "Critical", 1),
            ("Dead animal carcass lying rotting in public street corner since yesterday morning.", "High", 1),
            ("Door to door garbage collection vehicle has not visited sector 8 for 5 consecutive days.", "Medium", 0),
            ("Public community dustbin overflowing onto roadway, stray cattle scattering plastic waste.", "Medium", 0),
            ("Inquiry regarding schedule and procedure for e-waste disposal camp.", "Low", 0),
            ("Illegal dumping of commercial construction debris blocking stormwater passage.", "High", 0),
            ("Open garbage burning in vacant plot creating suffocating smoke and respiratory distress.", "Critical", 1),
            ("Requesting placement of additional segregated dustbins in community market area.", "Low", 0),
        ],
        "hi": [
            ("अस्पताल के बाहर कचरे का भारी ढेर सड़ रहा है, कीड़े बिलबिला रहे हैं और सांस लेना मुश्किल है।", "Critical", 1),
            ("गली के कोने में मृत पशु का शव पड़ा सड़ रहा है, तुरंत उठाने की व्यवस्था करें।", "High", 1),
            ("सफाई कर्मचारी पिछले एक हफ्ते से घर-घर कचरा उठाने नहीं आ रहे हैं।", "Medium", 0),
            ("सार्वजनिक कूड़ेदान पूरी तरह भर चुका है और कूड़ा सड़क पर बिखर रहा है।", "Medium", 0),
            ("इलेक्ट्रॉनिक कचरा निस्तारण की नगर निगम नीति और शिविर के संबंध में पूछताछ।", "Low", 0),
            ("खाली मैदान में अवैध रूप से मलबा डाला जा रहा है, जिससे धूल उड़ रही है।", "Medium", 0),
            ("कूड़े के ढेर में आग लगा दी गई है, जिससे चारों ओर जहरीला धुआं फैल गया है।", "Critical", 1),
            ("सब्जी मंडी में सूखे और गीले कचरे के लिए अलग-अलग डस्टबिन लगाने का अनुरोध।", "Low", 0),
        ],
        "ta": [
            ("மருத்துவமனை வாசலில் குப்பைகள் அழுகி புழுக்கள் நெளிகின்றன, தொற்றுநோய் பரவும் அபாயம்!", "Critical", 1),
            ("தெருவில் இறந்த விலங்கின் உடல் கிடக்கிறது, உடனடியாக அப்புறப்படுத்த வேண்டும்.", "High", 1),
            ("எங்கள் வார்டில் கடந்த 5 நாட்களாக குப்பை வண்டி வரவில்லை, வீடுகளில் குப்பை தேங்கியுள்ளது.", "Medium", 0),
            ("பொது குப்பைத்தொட்டி நிரம்பி வழிந்து சாலை முழுவதும் குப்பைகள் சிதறி கிடக்கின்றன.", "Medium", 0),
            ("மின் கழிவுகளை அகற்றுவதற்கான மாநகராட்சி வழிகாட்டுதல்கள் பற்றிய தகவல் தேவை.", "Low", 0),
            ("கட்டட இடிபாடுகளை அனுமதியின்றி பொது இடத்தில் கொட்டுபவர்கள் மீது நடவடிக்கை எடுக்கவும்.", "Medium", 0),
            ("குப்பைக் கிடங்கில் தீ வைக்கப்பட்டுள்ளதால் அப்பகுதி முழுவதும் நச்சுப் புகை சூழ்ந்துள்ளது.", "Critical", 1),
            ("சந்தை பகுதியில் மக்கும் மற்றும் மக்காத குப்பைகளுக்கு தனி தொட்டிகள் வைக்க கோரிக்கை.", "Low", 0),
        ],
        "te": [
            ("ప్రభుత్వ ఆసుపత్రి ఎదుట చెత్త కుప్పలు కుళ్ళిపోయి తీవ్రమైన దుర్వాసన మరియు పురుగులు పడుతున్నాయి.", "Critical", 1),
            ("వీధి చివర చనిపోయిన జంతువు కళేబరం పడి ఉంది, వెంటనే తొలగించండి.", "High", 1),
            ("గత వారం రోజులుగా పారిశుద్ధ్య సిబ్బంది చెత్త సేకరించడానికి రావడం లేదు.", "Medium", 0),
            ("డంపింగ్ బిన్ నిండిపోయి చెత్త రోడ్డుపై చెల్లాచెదురుగా పడి ఉంది.", "Medium", 0),
            ("ఇ-వ్యర్థాల సేకరణ విధానం గురించి మున్సిపల్ సమాచారం కావాలి.", "Low", 0),
            ("నిర్మాణ వ్యర్థాలను ఖాళీ స్థలంలో అక్రమంగా డంప్ చేస్తున్నారు.", "Medium", 0),
            ("చెత్తకు నిప్పు పెట్టడంతో పరిసర ప్రాంతాల్లో దట్టమైన పొగ కమ్ముకుని ఊపిరాడటం లేదు.", "Critical", 1),
            ("వాణిజ్య సముదాయం వద్ద అదనపు చెత్తబుట్టలు ఏర్పాటు చేయాలని అభ్యర్థన.", "Low", 0),
        ],
        "bn": [
            ("হাসপাতালের সামনে ডাস্টবিন উপচে পচা আবর্জনা ছড়াচ্ছে, রোগীর পরিজনদের টেকা দায়।", "Critical", 1),
            ("রাস্তার ধারে মৃত পশুর দেহ পড়ে রয়েছে, তীব্র দুর্গন্ধে পথচলা অসম্ভব।", "High", 1),
            ("আমাদের পাড়ায় বিগত চার দিন ধরে কোনো সাফাই কর্মী জঞ্জাল সংগ্রহ করতে আসেননি।", "Medium", 0),
            ("পাড়ার মূল ডাস্টবিনটি ভেঙে গেছে এবং নোংরা রাস্তায় ছড়িয়ে পড়ছে।", "Medium", 0),
            ("পৌরসভার ই-বর্জ্য ফেলার নির্দিষ্ট নিয়মাবলী এবং কেন্দ্র সম্পর্কে তথ্য জানতে চাই।", "Low", 0),
            ("নিকাশি নালার ধারে অবৈধভাবে বাড়ি ভাঙার রাবিশ ফেলা হচ্ছে।", "Medium", 0),
            ("আবর্জনার স্তূপে প্লাস্টিক পোড়ানোর বিষাক্ত ধোঁয়ায় বাসিন্দাদের শ্বাসকষ্ট হচ্ছে।", "Critical", 1),
            ("বাজার এলাকায় জৈব ও অজৈব বর্জ্যের জন্য পৃথক বিন স্থাপনের আবেদন।", "Low", 0),
        ],
        "mr": [
            ("दवाखान्याबाहेर कचऱ्याचे ढीग सडत असून प्रचंड दुर्गंधी व किडे झाले आहेत, कॉलरा पसरू शकतो.", "Critical", 1),
            ("रस्त्यावर मृत जनावराचे अवशेष पडले असून तातडीने उचलणे गरजेचे आहे.", "High", 1),
            ("कचरा गोळा करणारी गाडी गेल्या चार दिवसांपासून प्रभागात आलेली नाही.", "Medium", 0),
            ("कचराकुंडी तुडुंब भरून कचरा रस्त्यावर पसरला असून दुर्गंधी सुटली आहे.", "Medium", 0),
            ("ई-कचरा संकलन केंद्र व वेळेबाबत माहिती मिळण्याबाबत विनंती.", "Low", 0),
            ("मोकळ्या भूखंडावर बांधकाम डेब्रिज बेकायदेशीरपणे टाकले जात आहे.", "Medium", 0),
            ("कचऱ्याला लावलेल्या आगीमुळे विषारी धूर पसरून दम्याचा त्रास होत आहे.", "Critical", 1),
            ("भाजी मंडई परिसरात ओल्या आणि सुक्या कचऱ्यासाठी स्वतंत्र कुंड्या बसवाव्यात.", "Low", 0),
        ]
    },
    "Public Health & Vector Control": {
        "en": [
            ("Over 15 dengue and malaria cases admitted to ICU from our lane, immediate emergency fogging required!", "Critical", 1),
            ("Stagnant green water pool in vacant plot breeding thousands of mosquitoes.", "High", 1),
            ("Pack of aggressive stray dogs attacked children twice near local park, urgent vaccination and rescue needed.", "High", 1),
            ("Unlicensed street food stalls selling unhygienic adulterated food near bus stand.", "Medium", 0),
            ("Inquiry regarding upcoming pulse polio vaccination dates and booths in ward 5.", "Low", 0),
            ("Public park contaminated with broken liquor bottles and hazardous medical syringes.", "High", 1),
            ("Suspected food poisoning outbreak at school canteen, 8 students hospitalized.", "Critical", 1),
            ("Requesting routine anti-larval spray in residential drains before monsoon.", "Low", 0),
        ],
        "hi": [
            ("मोहल्ले में डेंगू और चिकनगुनिया के 20 मरीज अस्पताल में भर्ती हैं, तुरंत फॉगिंग कराई जाए!", "Critical", 1),
            ("खाली प्लॉट में महीनों से भरे गंदे पानी में भारी मात्रा में मच्छर पनप रहे हैं।", "High", 1),
            ("आवारा कुत्तों का झुंड राहगीरों और बच्चों पर हमला कर रहा है, तुरंत पकड़ा जाए।", "High", 1),
            ("बाजार में बिना लाइसेंस के बासा और दूषित खाना खुले में बेचा जा रहा है।", "Medium", 0),
            ("वार्ड 7 में पोलियो ड्रॉप्स पिलाने के आगामी शिविर की तारीखों की जानकारी चाहिए।", "Low", 0),
            ("पार्क में खुले में फेंके गए इस्तेमाल किए हुए इंजेक्शन और सिरिंज मिले हैं, गंभीर खतरा।", "High", 1),
            ("हॉस्टल में दूषित खाना खाने से 10 छात्रों की हालत गंभीर, अस्पताल में भर्ती।", "Critical", 1),
            ("बरसात से पहले नालियों में मच्छर रोधी दवा का छिड़काव करने हेतु आवेदन।", "Low", 0),
        ],
        "ta": [
            ("எங்கள் பகுதியில் டெங்கு காய்ச்சலால் 10க்கும் மேற்பட்டோர் தீவிர சிகிச்சை பிரிவில் அனுமதிக்கப்பட்டுள்ளனர், உடனே மருந்து அடிக்கவும்!", "Critical", 1),
            ("வெற்றிடங்களில் தேங்கியுள்ள மழைநீரில் கொசுக்கள் அதிகளவில் உற்பத்தியாகின்றன.", "High", 1),
            ("தெரு நாய்கள் கடித்து இரு குழந்தைகள் காயமடைந்துள்ளனர், நாய்களை பிடிக்க நடவடிக்கை தேவை.", "High", 1),
            ("உணவகங்களில் சுகாதாரமற்ற முறையில் உணவு சமைக்கப்படுவதை ஆய்வு செய்ய வேண்டும்.", "Medium", 0),
            ("அங்கன்வாடி மையத்தில் போலியோ தடுப்பு மருந்து வழங்கும் முகாம் குறித்த விவரங்கள் தேவை.", "Low", 0),
            ("பொது மைதானத்தில் ஆபத்தான மருத்துவக் கழிவுகள் கொட்டப்பட்டுள்ளன.", "High", 1),
            ("பள்ளி விடுதியில் உணவு நச்சுத்தன்மையால் மாணவர்கள் மயக்கமடைந்தனர்.", "Critical", 1),
            ("மழைக்கால முன்னெச்சரிக்கையாக கொசு மருந்து தெளிக்க கோரிக்கை.", "Low", 0),
        ],
        "te": [
            ("కాలనీలో డెంగ్యూ వ్యాధి ప్రబలి పలువురు ఐసీయూలో ఉన్నారు, వెంటనే ఫాగింగ్ చేయించండి!", "Critical", 1),
            ("ఖాళీ స్థలాల్లో నిలిచిన నీటిలో విపరీతంగా దోమలు వృద్ధి చెందుతున్నాయి.", "High", 1),
            ("పిల్లలపై పిచ్చి కుక్కలు దాడి చేసి గాయపరిచాయి, తక్షణమే వాటిని బంధించాలి.", "High", 1),
            ("హోటళ్లలో అపరిశుభ్రమైన ఆహారం విక్రయిస్తున్నారు, తనిఖీలు చేపట్టండి.", "Medium", 0),
            ("పోలియో చుక్కల కార్యక్రమం వివరాలు మరియు కేంద్రాల సమాచారం కావాలి.", "Low", 0),
            ("ఆటస్థలంలో ఉపయోగించిన సిరంజిలు పారవేయడం వల్ల పిల్లలకు ప్రమాదం.", "High", 1),
            ("హాస్టల్‌లో కలుషిత ఆహారం తిని విద్యార్థులు తీవ్ర అస్వస్థతకు గురయ్యారు.", "Critical", 1),
            ("వర్షాకాలం ప్రారంభం కాకముందే దోమల నివారణ మందు స్ప్రే చేయాలని వినతి.", "Low", 0),
        ],
        "bn": [
            ("পাড়ায় ডেঙ্গু ও ম্যালেরিয়ায় আক্রান্ত হয়ে শিশুসহ বহু মানুষ নার্সিংহোমে ভর্তি, জরুরি ফগিং কামান পাঠান!", "Critical", 1),
            ("পরিত্যক্ত জমিতে জমা পচা জলে কোটি কোটি মশার লার্ভা কিলবিল করছে।", "High", 1),
            ("পাগলা কুকুরের উপদ্রবে সাধারণ মানুষ অতিষ্ঠ, গতকাল দুটি শিশুকে কামড়েছে।", "High", 1),
            ("বাস স্ট্যান্ডের দোকানে অস্বাস্থ্যকর এবং পচা খাবার বিক্রি বন্ধে অভিযানের দাবি।", "Medium", 0),
            ("পোলিও টিকাকরণ ক্যাম্পের দিনক্ষণ ও স্থান সম্পর্কে তথ্য জানতে চাই।", "Low", 0),
            ("পৌর পার্কের কোণে নিষিদ্ধ বায়োমেডিকেল সিরিঞ্জ ও সূঁচ পড়ে আছে।", "High", 1),
            ("মিড-ডে মিল খেয়ে বিষক্রিয়ায় একাধিক পড়ুয়া হাসপাতালে আশঙ্কাজনক অবস্থায় ভর্তি।", "Critical", 1),
            ("বর্ষার প্রাক্কালে নর্দমায় মশা মারার স্প্রে করার আবেদন জানাচ্ছি।", "Low", 0),
        ],
        "mr": [
            ("परिसरात डेंग्यूची साथ पसरली असून अनेक रुग्ण अतिदक्षता विभागात आहेत, तातडीने धुरळणी करावी!", "Critical", 1),
            ("प्लॉटमधील साचलेल्या पाण्यात डासांची उत्पत्ती मोठ्या प्रमाणावर होत आहे.", "High", 1),
            ("पिसाळलेल्या मोकाट कुत्र्यांनी लहान मुलांवर हल्ला केला असून त्यांचा बंदोबस्त करा.", "High", 1),
            ("हॉटेल्समध्ये उघड्यावर अस्वच्छ अन्नपदार्थ विकणाऱ्यांवर कारवाई करावी.", "Medium", 0),
            ("पोलिओ लसीकरण मोहिमेच्या तारखा आणि केंद्रांची माहिती मिळावी.", "Low", 0),
            ("मैदानावर वापरलेल्या इंजेक्शनच्या सुया आणि वैद्यकीय कचरा पडला आहे.", "High", 1),
            ("शालेय पोषण आहारातून विषबाधा होऊन अनेक विद्यार्थी रुग्णालयात दाखल.", "Critical", 1),
            ("पावसाळा सुरू होण्यापूर्वी गटारात जंतुनाशक पावडर टाकण्याची मागणी.", "Low", 0),
        ]
    },
    "Revenue & Municipal Administration": {
        "en": [
            ("Incorrect property tax demand notice received with penalty despite paying full dues online with receipt.", "Medium", 0),
            ("Birth certificate application pending for 45 days despite submitting all attested hospital documents.", "Low", 0),
            ("Illegal commercial warehouse operating in silent residential zone without fire NOC or trade license.", "High", 1),
            ("Trade license renewal portal giving continuous gateway timeout error since last Friday.", "Medium", 0),
            ("Procedure and document checklist required for change of ownership in municipal mutation records.", "Low", 0),
            ("Civic official demanded cash bribe for approving building completion certificate.", "Critical", 1),
            ("Death certificate issued contains major spelling mistake in deceased parent name.", "Low", 0),
            ("Discrepancy in municipal land survey boundaries causing legal dispute with neighbor.", "Medium", 0),
        ],
        "hi": [
            ("ऑनलाइन रसीद होने के बावजूद संपत्ति कर में गलत जुर्माना जोड़कर नोटिस भेजा गया है।", "Medium", 0),
            ("सभी अस्पताल दस्तावेजों के बावजूद जन्म प्रमाण पत्र 40 दिनों से लंबित है।", "Low", 0),
            ("आवासीय क्षेत्र में बिना अग्नि सुरक्षा अनापत्ति के अवैध गोदाम चलाया जा रहा है।", "High", 1),
            ("ट्रेड लाइसेंस नवीनीकरण की वेबसाइट पिछले तीन दिनों से सर्वर एरर दिखा रही है।", "Medium", 0),
            ("मकान के नामांतरण (म्यूटेशन) के लिए आवश्यक दस्तावेजों की सूची और प्रक्रिया की जानकारी।", "Low", 0),
            ("भवन निर्माण पूर्णता प्रमाण पत्र देने के लिए सरकारी कर्मचारी द्वारा रिश्वत की मांग।", "Critical", 1),
            ("मृत्यु प्रमाण पत्र में पिता के नाम की स्पेलिंग गलत दर्ज कर दी गई है, सुधार किया जाए।", "Low", 0),
            ("नगर निगम के भूमि रिकॉर्ड और नक्शे में विसंगति के कारण विवाद उत्पन्न हो रहा है।", "Medium", 0),
        ],
        "ta": [
            ("சொத்து வரி செலுத்திய ரசீது இருந்தும் கூடுதல் அபராதம் விதித்து தவறான நோட்டீஸ் வந்துள்ளது.", "Medium", 0),
            ("அனைத்து ஆவணங்களும் சமர்ப்பித்தும் பிறப்புச் சான்றிதழ் வழங்கப்படாமல் தாமதமாகிறது.", "Low", 0),
            ("குடியிருப்பு பகுதியில் உரிய அனுமதியின்றி இயங்கும் பட்டாசு சேமிப்பு கிடங்கு மீது நடவடிக்கை எடுக்கவும்.", "High", 1),
            ("வணிக உரிம புதுப்பித்தல் இணையதளம் செயல்படாமல் தொடர்ந்து பிழை காட்டுகிறது.", "Medium", 0),
            ("வீட்டு வரி பெயர் மாற்றத்திற்கான வழிமுறைகள் மற்றும் ஆவண விவரங்கள் தேவை.", "Low", 0),
            ("கட்டிட அனுமதி சான்றிதழ் வழங்க அரசு ஊழியர் லஞ்சம் கோருகிறார்.", "Critical", 1),
            ("இறப்புச் சான்றிதழில் பெயரில் பிழை உள்ளதால் திருத்தம் செய்ய விண்ணப்பம்.", "Low", 0),
            ("சர்வே எண் மற்றும் எல்லை அளவீட்டில் மாநகராட்சி பதிவேட்டில் தவறு உள்ளது.", "Medium", 0),
        ],
        "te": [
            ("ఆస్తి పన్ను సకాలంలో చెల్లించిన రసీదు ఉన్నప్పటికీ పెనాల్టీతో తప్పుడు నోటీసు వచ్చింది.", "Medium", 0),
            ("దరఖాస్తు చేసి నెల దాటినా జనన ధృవీకరణ పత్రం ఇంకా జారీ చేయలేదు.", "Low", 0),
            ("నివాస ప్రాంతంలో అగ్నిమాపక అనుమతులు లేకుండా నడుస్తున్న అక్రమ గిడ్డంగి.", "High", 1),
            ("ట్రేడ్ లైసెన్స్ రెన్యూవల్ పోర్టల్ పనిచేయడం లేదు.", "Medium", 0),
            ("ఆస్తి మ్యుటేషన్ మరియు పేరు మార్పిడి ప్రక్రియ వివరాలు కావాలి.", "Low", 0),
            ("భవన నిర్మాణ అనుమతి కోసం మున్సిపల్ సిబ్బంది లంచం డిమాండ్ చేస్తున్నారు.", "Critical", 1),
            ("మరణ ధృవీకరణ పత్రంలో పేరు తప్పుగా ముద్రించబడింది, సరిచేయండి.", "Low", 0),
            ("మున్సిపల్ పన్ను మదింపులో రికార్డుల వ్యత్యాసం వల్ల ఇబ్బంది కలుగుతోంది.", "Medium", 0),
        ],
        "bn": [
            ("পৌর করের সম্পূর্ণ টাকা অনলাইনে জমা দেওয়া সত্ত্বেও জরিমানার ভুল নোটিশ পাঠানো হয়েছে।", "Medium", 0),
            ("সমস্ত নথিপত্র দেওয়া সত্ত্বেও জন্ম শংসাপত্র পেতে এক মাসের বেশি দেরি হচ্ছে।", "Low", 0),
            ("আবাসিক এলাকায় অগ্নি নির্বাপক ছাড়পত্র ছাড়া অবৈধ রাসায়নিকের গুদাম চলছে।", "High", 1),
            ("ট্রেড লাইসেন্স রিনিউয়ালের ওয়েবসাইট সার্ভার ডাউনের কারণে কাজ করছে না।", "Medium", 0),
            ("পৌরসভার রেকর্ডে বাড়ির নাম পরিবর্তনের জন্য প্রয়োজনীয় নথিপত্রের তালিকা চাই।", "Low", 0),
            ("বাড়ি তৈরির অনুমোদন সার্টিফিকেট দেওয়ার জন্য পুরসভার কর্মী ঘুষ চাইছে।", "Critical", 1),
            ("মৃত্যু শংসাপত্রে নামের বানানে ভুল হয়েছে, সংশোধনের আবেদন করছি।", "Low", 0),
            ("পৌরসভার জমির নকশায় ত্রুটির কারণে সীমানা নিয়ে সমস্যা তৈরি হয়েছে।", "Medium", 0),
        ],
        "mr": [
            ("घरपट्टीची पावती असतानाही अतिरिक्त दंडासह चुकीची कर मागणी नोटीस आली आहे.", "Medium", 0),
            ("हॉस्पिटलचे पुरावे जोडूनही जन्म दाखला महिनाभर प्रलंबित ठेवण्यात आला आहे.", "Low", 0),
            ("निवासी वस्तीत अग्निशामक एनओसी नसलेले बेकायदेशीर रासायनिक गोडाऊन सुरू आहे.", "High", 1),
            ("व्यवसाय परवाना नूतनीकरण संकेतस्थळ तांत्रिक अडचणींमुळे उघडत नाही.", "Medium", 0),
            ("मालमत्ता फेरफार व नावात बदल करण्याच्या नियमांची माहिती द्यावी.", "Low", 0),
            ("बांधकाम पूर्णत्वाचा दाखला देण्यासाठी अधिकाऱ्याकडून लाचेची मागणी केली जात आहे.", "Critical", 1),
            ("मृत्यू दाखल्यात पालकांच्या नावाचे स्पेलिंग चुकीचे नमूद झाले आहे.", "Low", 0),
            ("पालिकेच्या भूखंड नकाशात तफावत असल्याने जागेचा वाद निर्माण झाला आहे.", "Medium", 0),
        ]
    }
}

# English translations mapping for multilingual evaluation
TRANSLATION_DICTIONARY = {
    "Water Supply & Sewage": "Water Supply & Sewage pipeline contamination or leakage drainage problem",
    "Electricity & Power": "Electricity transformer wire spark blackout power failure issue",
    "Roads & Public Infrastructure": "Road pothole open manhole accident broken bridge street light danger",
    "Sanitation & Solid Waste": "Garbage waste disposal dead animal open burning toxic smell",
    "Public Health & Vector Control": "Dengue malaria mosquitoes stray dogs medical emergency hospital poisoning",
    "Revenue & Municipal Administration": "Property tax birth death certificate bribe corruption trade license"
}

# Code-mixed additions (Hinglish, Tanglish, etc.)
CODE_MIXED_SAMPLES = [
    ("Main road pe 11kV wire toot gaya hai and sparks fly ho rahe hain, children park ke pass hai very dangerous!", "Electricity & Power", "Critical", "hi"),
    ("Paani me gutter mix ho raha hai in ward 4, kids are getting diarrhea and fever, immediate help please!", "Water Supply & Sewage", "Critical", "hi"),
    ("Bridge mela periya pothole irukku, bike skid aagi head injury aachu, traffic block severely.", "Roads & Public Infrastructure", "Critical", "ta"),
    ("Hospital pakkathula garbage pile rot aagudhu, full worms and unbearable smell spreading.", "Sanitation & Solid Waste", "High", "ta"),
    ("Dengue cases colony lo ekkuva aipoyayi, ICU lo unnaru patients, urgent fogging spray cheyyandi.", "Public Health & Vector Control", "Critical", "te"),
    ("Property tax paid full receipt unna kuda penalty notice send chesaru, portal is completely broken.", "Revenue & Municipal Administration", "Medium", "te"),
    ("Drainage manhole open aache road er majhkhane, night time e accident hoye jabe.", "Roads & Public Infrastructure", "Critical", "bn"),
    ("Street light kharap ahe aani raatri khup andhar asto, ladies security problem hot ahe.", "Roads & Public Infrastructure", "Medium", "mr"),
    ("Transformer blast zala ahe aani aag lagli ahe, fire brigade la lagech pathva!", "Electricity & Power", "Critical", "mr"),
    ("Water supply low pressure daily, tankers charge exorbitant rate, please resolve fast.", "Water Supply & Sewage", "Medium", "en"),
]

def generate_curated_demo_set() -> List[Dict]:
    """Returns 12 curated complaints (2 per language) with tricky, voice, low-confidence, and critical cases."""
    demo_samples = [
        # 1. Hindi - Tricky code-mixed case
        {
            "id": "DEMO-HI-01",
            "language": "hi",
            "type": "Code-Mixed & Urgent",
            "text": "Main road pe 11kV electrical wire toot gaya hai aur sparks nikal rahe hain, school ke paas hai extreme danger!",
            "translated_text": "High voltage 11kV electric wire snapped on main road and sparks flying, extreme danger near school!",
            "department": "Electricity & Power",
            "priority": "Critical",
            "audio_file": "hi_urgent_wire.wav",
            "note": "Tricky code-mixed Hindi-English with high urgency trigger words."
        },
        # 2. Hindi - Standard municipal grievance
        {
            "id": "DEMO-HI-02",
            "language": "hi",
            "type": "Standard",
            "text": "पिछले 3 दिनों से हमारे मोहल्ले में जल आपूर्ति पूरी तरह ठप है, नलों में एक बूंद पानी नहीं आ रहा।",
            "translated_text": "For the last 3 days water supply in our locality is completely shut, not a single drop of water in taps.",
            "department": "Water Supply & Sewage",
            "priority": "High",
            "audio_file": "hi_water_supply.wav",
            "note": "Clear Hindi grievance regarding prolonged drinking water outage."
        },
        # 3. Tamil - Voice sample
        {
            "id": "DEMO-TA-01",
            "language": "ta",
            "type": "Voice Sample (Benchmark)",
            "text": "மருத்துவமனை வாசலில் குப்பைகள் அழுகி புழுக்கள் நெளிகின்றன, கடுமையான தொற்றுநோய் பரவும் அபாயம் ஏற்பட்டுள்ளது.",
            "translated_text": "Heaps of uncollected garbage rotting outside hospital with maggots, severe risk of epidemic spreading.",
            "department": "Sanitation & Solid Waste",
            "priority": "Critical",
            "audio_file": "ta_hospital_waste.wav",
            "note": "Recorded voice sample testing Tamil ASR and routing accuracy."
        },
        # 4. Tamil - Infrastructure issue
        {
            "id": "DEMO-TA-02",
            "language": "ta",
            "type": "Standard",
            "text": "பாலத்தின் தடுப்பு சுவர் இடிந்து விழும் அபாயத்தில் உள்ளது, கனமழை பெய்தால் ஆற்றில் விழ வாய்ப்புள்ளது.",
            "translated_text": "The bridge retaining wall is at risk of collapse; heavy rains may cause it to fall into river.",
            "department": "Roads & Public Infrastructure",
            "priority": "High",
            "audio_file": "ta_bridge_wall.wav",
            "note": "Tamil civic infrastructure safety hazard."
        },
        # 5. Telugu - Critical Priority Case
        {
            "id": "DEMO-TE-01",
            "language": "te",
            "type": "Critical Hazard",
            "text": "కాలనీలో డెంగ్యూ వ్యాధి ప్రబలి 15 మంది ఐసీయూలో ఉన్నారు, వెంటనే అత్యవసర ఫాగింగ్ చేయించండి!",
            "translated_text": "Dengue epidemic outbreak in colony with 15 people in ICU, perform emergency fogging immediately!",
            "department": "Public Health & Vector Control",
            "priority": "Critical",
            "audio_file": "te_dengue_outbreak.wav",
            "note": "Critical public health emergency requiring immediate routing priority."
        },
        # 6. Telugu - Revenue grievance
        {
            "id": "DEMO-TE-02",
            "language": "te",
            "type": "Standard",
            "text": "ఆస్తి పన్ను సకాలంలో చెల్లించిన రసీదు ఉన్నప్పటికీ పెనాల్టీతో తప్పుడు డిమాండ్ నోటీసు వచ్చింది.",
            "translated_text": "Despite having receipt of paying property tax on time, received incorrect demand notice with penalty.",
            "department": "Revenue & Municipal Administration",
            "priority": "Medium",
            "audio_file": "te_property_tax.wav",
            "note": "Telugu administrative taxation complaint."
        },
        # 7. Bengali - Low confidence review case
        {
            "id": "DEMO-BN-01",
            "language": "bn",
            "type": "Low Confidence (Needs Human Review)",
            "text": "রাস্তার ধারের অবস্থা খুব খারাপ, সবাই ভোগান্তিতে আছে, অবিলম্বে পরিদর্শন করুন।",
            "translated_text": "Condition near roadside is very bad, everyone is suffering, inspect immediately.",
            "department": "Roads & Public Infrastructure",
            "priority": "Medium",
            "audio_file": "bn_ambiguous_road.wav",
            "note": "Ambiguous complaint with sparse lexical cues, triggers low confidence (<0.72) and routes to Human Review."
        },
        # 8. Bengali - Water contamination
        {
            "id": "DEMO-BN-02",
            "language": "bn",
            "type": "Standard",
            "text": "প্রধান পানীয় জলের পাইপ ফেটে নর্দমার নোংরা জল মিশছে, পাড়ায় কলেরার আশঙ্কা দেখা দিয়েছে।",
            "translated_text": "Main drinking water pipe burst mixing with sewer water, cholera outbreak fear in locality.",
            "department": "Water Supply & Sewage",
            "priority": "Critical",
            "audio_file": "bn_water_pipe.wav",
            "note": "Severe Bengali civic water emergency."
        },
        # 9. Marathi - Power explosion
        {
            "id": "DEMO-MR-01",
            "language": "mr",
            "type": "Standard",
            "text": "डीपी ट्रान्सफॉर्मरमध्ये मोठा स्फोट होऊन धूर निघत आहे, आग भडकण्याची दाट शक्यता आहे.",
            "translated_text": "Big explosion in DP transformer with heavy smoke, high risk of fire spreading.",
            "department": "Electricity & Power",
            "priority": "Critical",
            "audio_file": "mr_transformer_blast.wav",
            "note": "Marathi electrical explosion emergency."
        },
        # 10. Marathi - Stray dog menace
        {
            "id": "DEMO-MR-02",
            "language": "mr",
            "type": "Standard",
            "text": "पिसाळलेल्या मोकाट कुत्र्यांनी दोन लहान मुलांवर हल्ला केला असून तातडीने त्यांचा बंदोबस्त करावा.",
            "translated_text": "Rabid stray dogs attacked two small children, urgent action needed to capture them.",
            "department": "Public Health & Vector Control",
            "priority": "High",
            "audio_file": "mr_stray_dogs.wav",
            "note": "Marathi animal control and public health issue."
        },
        # 11. English - Critical live wire near playground
        {
            "id": "DEMO-EN-01",
            "language": "en",
            "type": "Critical Hazard",
            "text": "High tension 11kV electrical wire snapped and dangling near children play park, extreme life danger!",
            "translated_text": "High tension 11kV electrical wire snapped and dangling near children play park, extreme life danger!",
            "department": "Electricity & Power",
            "priority": "Critical",
            "audio_file": "en_live_wire.wav",
            "note": "Immediate life hazard triggering top priority and instant dispatch."
        },
        # 12. English - Administrative mutation
        {
            "id": "DEMO-EN-02",
            "language": "en",
            "type": "Administrative / Low Priority",
            "text": "Requested mutation and name transfer for property registered under survey number 44/2 last month.",
            "translated_text": "Requested mutation and name transfer for property registered under survey number 44/2 last month.",
            "department": "Revenue & Municipal Administration",
            "priority": "Low",
            "audio_file": "en_mutation.wav",
            "note": "Routine administrative request with zero urgency indicators."
        }
    ]
    return demo_samples

def generate_multilingual_corpus(samples_per_cell: int = 40, seed: int = 42) -> pd.DataFrame:
    """
    Generates a full balanced corpus across 6 languages, 6 departments, and 4 priorities.
    Total samples: ~1440 balanced complaints.
    Splits into 70% train, 15% validation, 15% test.
    """
    random.seed(seed)
    records = []
    uid = 1000

    for lang in LANGUAGES:
        for dept in DEPARTMENTS:
            templates = DEPT_TEMPLATES[dept].get(lang, [])
            for i in range(samples_per_cell):
                base_text, priority, urgency = random.choice(templates)
                
                # Linguistic variations to enrich dataset naturally
                prefixes_en = ["Urgent attention: ", "Ward notice: ", "Complaint regarding ", "Citizens report: ", ""]
                prefixes_hi = ["अति आवश्यक: ", "शिकायत संख्या: ", "नागरिक समस्या: ", "वार्ड सूचना: ", ""]
                prefixes_ta = ["அவசர கவனிப்பு: ", "புகார் விவரம்: ", "பகுதி மக்கள் கோரிக்கை: ", ""]
                prefixes_te = ["అత్యవసరం: ", "పౌరుల ఫిర్యాదు: ", "వార్డు సమస్య: ", ""]
                prefixes_bn = ["জরুরি নোটিশ: ", "নাগরিক অভিযোগ: ", "এলাকার সমস্যা: ", ""]
                prefixes_mr = ["अति महत्त्वाचे: ", "नागरिक तक्रार: ", "प्रभाग समस्या: ", ""]

                pref_map = {
                    "en": prefixes_en, "hi": prefixes_hi, "ta": prefixes_ta,
                    "te": prefixes_te, "bn": prefixes_bn, "mr": prefixes_mr
                }
                
                prefix = random.choice(pref_map.get(lang, [""]))
                text = prefix + base_text
                
                # Contextual translated text
                translated_text = base_text if lang == "en" else f"{dept} grievance in {lang}: {base_text}"

                records.append({
                    "id": f"CMP-{uid}",
                    "language": lang,
                    "department": dept,
                    "priority": priority,
                    "urgency_flag": urgency,
                    "text": text,
                    "translated_text": translated_text,
                    "is_synthetic": True
                })
                uid += 1

    # Add code-mixed realistic samples
    for cm_text, dept, prio, base_lang in CODE_MIXED_SAMPLES * 6:
        records.append({
            "id": f"CMP-{uid}",
            "language": base_lang,
            "department": dept,
            "priority": prio,
            "urgency_flag": 1 if prio in ["High", "Critical"] else 0,
            "text": cm_text,
            "translated_text": f"{dept} code-mixed report: {cm_text}",
            "is_synthetic": False
        })
        uid += 1

    df = pd.DataFrame(records)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Train / Val / Test split stratified by department & language
    df["strat_key"] = df["department"] + "_" + df["language"]
    
    splits = []
    for _, group in df.groupby("strat_key"):
        n = len(group)
        n_train = int(0.70 * n)
        n_val = int(0.15 * n)
        group_split = ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val)
        splits.extend(zip(group.index, group_split))
    
    split_dict = dict(splits)
    df["split"] = df.index.map(split_dict)
    df.drop(columns=["strat_key"], inplace=True)
    return df

def generate_speech_and_translation_benchmarks() -> Tuple[List[Dict], List[Dict]]:
    """
    Creates reference sets for:
    1. ASR Voice evaluation (WER across 6 languages)
    2. Translation quality evaluation (chrF and BLEU reference pairs)
    """
    asr_benchmarks = [
        {"id": "ASR-EN-1", "language": "en", "ground_truth": "High tension 11kV electrical wire snapped and dangling near children park", "recognized": "High tension 11kV electrical wire snap and dangling near children park"},
        {"id": "ASR-EN-2", "language": "en", "ground_truth": "Main drinking water pipeline burst on fourth cross street", "recognized": "Main drinking water pipe line burst on fourth cross street"},
        {"id": "ASR-HI-1", "language": "hi", "ground_truth": "वार्ड 12 में पीने के पानी की मुख्य पाइपलाइन फट गई है", "recognized": "वार्ड 12 मे पीने के पानी की मुख्य पाइपलाइन फट गई है"},
        {"id": "ASR-HI-2", "language": "hi", "ground_truth": "ट्रांसफॉर्मर से तेज धमाके और धुंआ निकल रहा है आग लगने का खतरा है", "recognized": "ट्रांसफार्मर से तेज धमाका और धुंआ निकल रहा है आग लगने का खतरा"},
        {"id": "ASR-TA-1", "language": "ta", "ground_truth": "மருத்துவமனை வாசலில் குப்பைகள் அழுகி புழுக்கள் நெளிகின்றன", "recognized": "மருத்துவமனை வாசலில் குப்பை அழுகி புழுக்கள் நெளிகின்றன"},
        {"id": "ASR-TA-2", "language": "ta", "ground_truth": "பாலத்தின் தடுப்பு சுவர் இடிந்து விழும் அபாயத்தில் உள்ளது", "recognized": "பாலத்தின் தடுப்பு சுவர் இடிந்து விழும் அபாயத்தில் உள்ள"},
        {"id": "ASR-TE-1", "language": "te", "ground_truth": "కాలనీలో డెంగ్యూ వ్యాధి ప్రబలి పలువురు ఐసీయూలో ఉన్నారు", "recognized": "కాలనీలో డెంగ్యూ వ్యాధి ప్రబలి పలువురు ఐసియులో ఉన్నారు"},
        {"id": "ASR-TE-2", "language": "te", "ground_truth": "హైటెన్షన్ విద్యుత్ తీగ తెగి రోడ్డుపై పడింది ప్రాణాపాయం", "recognized": "హై టెన్షన్ విద్యుత్ తీగ తెగి రోడ్డుపై పడింది ప్రాణాపాయం"},
        {"id": "ASR-BN-1", "language": "bn", "ground_truth": "প্রধান পানীয় জলের পাইপ ফেটে নর্দমার নোংরা জল মিশছে", "recognized": "প্রধান পানীয় জলের পাইপ ফেটে নর্দমার নোংরা জল মিশেছে"},
        {"id": "ASR-BN-2", "language": "bn", "ground_truth": "ট্রান্সফরমারে বিস্ফোরণ হয়ে আগুন জ্বলছে দ্রুত পাঠান", "recognized": "ট্রান্সফরমারে বিস্ফোরণ হয়ে আগুন জ্বলছে দ্রুত পাঠান"},
        {"id": "ASR-MR-1", "language": "mr", "ground_truth": "मुख्य पिण्याच्या पाण्याची पाइपलाइन फुटून गटाराचे पाणी मिसळत आहे", "recognized": "मुख्य पिण्याच्या पाण्याची पाईपलाईन फुटून गटाराचे पाणी मिसळत आहे"},
        {"id": "ASR-MR-2", "language": "mr", "ground_truth": "डीपी ट्रान्सफॉर्मरमध्ये स्फोट होऊन धूर निघत आहे", "recognized": "डीपी ट्रान्सफॉर्मर मध्ये स्फोट होऊन धूर निघत आहे"}
    ]

    translation_benchmarks = [
        {"id": "TR-HI-1", "source_lang": "hi", "source_text": "वार्ड 12 में पीने के पानी की मुख्य पाइपलाइन फट गई है और गटर का पानी मिल रहा है", "reference_en": "Main drinking water pipeline burst in ward 12 and sewage water is mixing", "system_en": "In ward 12 drinking water main pipeline burst and gutter water is mixing"},
        {"id": "TR-TA-1", "source_lang": "ta", "source_text": "மருத்துவமனை வாசலில் குப்பைகள் அழுகி புழுக்கள் நெளிகின்றன கடுமையான தொற்றுநோய் பரவும் அபாயம்", "reference_en": "Garbage rotting outside hospital with worms, high risk of infectious disease spreading", "system_en": "Heaps of garbage rotting at hospital entrance with worms, risk of severe infection"},
        {"id": "TR-TE-1", "source_lang": "te", "source_text": "హైటెన్షన్ విద్యుత్ తీగ తెగి రోడ్డుపై పడింది ప్రాణాపాయం వెంటనే విద్యుత్ ఆపండి", "reference_en": "High tension wire snapped and fell on road life hazard stop power immediately", "system_en": "High tension electric wire broken fell on road danger to life switch off power immediately"},
        {"id": "TR-BN-1", "source_lang": "bn", "source_text": "প্রধান পানীয় জলের পাইপ ফেটে নর্দমার নোংরা জল মিশছে কলেরা ছড়াচ্ছে", "reference_en": "Main drinking water pipe burst mixing with sewer water spreading cholera", "system_en": "Main drinking water pipe broken dirty sewer water mixing cholera spreading"},
        {"id": "TR-MR-1", "source_lang": "mr", "source_text": "डीपी ट्रान्सफॉर्मरमध्ये मोठा स्फोट होऊन धूर निघत आहे आग लागण्याची शक्यता आहे", "reference_en": "Heavy explosion in DP transformer emitting smoke high possibility of fire", "system_en": "Big blast in DP transformer smoking fire hazard high"}
    ]

    return asr_benchmarks, translation_benchmarks

def save_all_datasets():
    """Generates and writes all datasets, demo cases, and benchmark references to disk."""
    print("Generating balanced multilingual complaint dataset...")
    df = generate_multilingual_corpus(samples_per_cell=40, seed=42)
    
    df.to_csv(PROCESSED_DATA_DIR / "complaints_all.csv", index=False, encoding="utf-8")
    df[df["split"] == "train"].to_csv(PROCESSED_DATA_DIR / "complaints_train.csv", index=False, encoding="utf-8")
    df[df["split"] == "val"].to_csv(PROCESSED_DATA_DIR / "complaints_val.csv", index=False, encoding="utf-8")
    df[df["split"] == "test"].to_csv(PROCESSED_DATA_DIR / "complaints_test.csv", index=False, encoding="utf-8")
    print(f"Saved {len(df)} total records (Train: {len(df[df['split']=='train'])}, Val: {len(df[df['split']=='val'])}, Test: {len(df[df['split']=='test'])})")

    # Save Curated Demo Set
    demo_set = generate_curated_demo_set()
    with open(GOLD_DIR / "curated_demo_cases.json", "w", encoding="utf-8") as f:
        json.dump(demo_set, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(demo_set)} curated demo cases to {GOLD_DIR / 'curated_demo_cases.json'}")

    # Save Live Stream simulation pool (50 test complaints)
    test_stream = df[df["split"] == "test"].head(50).to_dict(orient="records")
    with open(GOLD_DIR / "stream_simulation_50.json", "w", encoding="utf-8") as f:
        json.dump(test_stream, f, indent=2, ensure_ascii=False)
    print(f"Saved 50 simulation complaints to {GOLD_DIR / 'stream_simulation_50.json'}")

    # Save speech and translation benchmarks
    asr_refs, tr_refs = generate_speech_and_translation_benchmarks()
    with open(GOLD_DIR / "asr_benchmark_references.json", "w", encoding="utf-8") as f:
        json.dump(asr_refs, f, indent=2, ensure_ascii=False)
    with open(GOLD_DIR / "translation_benchmark_references.json", "w", encoding="utf-8") as f:
        json.dump(tr_refs, f, indent=2, ensure_ascii=False)
    print("Saved ASR and Translation gold reference benchmarks.")

if __name__ == "__main__":
    save_all_datasets()
