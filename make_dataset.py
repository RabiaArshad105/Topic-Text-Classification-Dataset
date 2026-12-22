"""Create a reproducible, self-contained six-topic text dataset."""
import random
import pandas as pd

random.seed(42)
DATA = {
'Technology': {
'who':['software developers','computer engineers','technology companies','research scientists','mobile users'],
'action':['released a new smartphone','built a faster processor','improved cloud security','trained an artificial intelligence model','updated the operating system','designed a computer network','tested a robotics system','launched a useful mobile application'],
'where':['in the technology industry','at the research laboratory','for digital devices','during the software conference','for online services'],
'end':['The update improves performance and data protection.','The system uses modern computing tools.','Experts discussed the latest digital innovation.']},
'Sports': {
'who':['the football team','the national cricket squad','the tennis player','the basketball club','the young athlete'],
'action':['won the championship match','trained for the final tournament','scored a winning goal','broke the national record','improved team performance','defeated a strong opponent','prepared for the next season','completed an intense practice session'],
'where':['at the city stadium','during the weekend competition','in the league final','at the sports ground','in the international tournament'],
'end':['The coach praised the players after the game.','Fans celebrated the impressive result.','The competition attracted a large crowd.']},
'Health': {
'who':['medical researchers','health professionals','the hospital team','nutrition experts','family doctors'],
'action':['studied healthy eating habits','recommended regular exercise','developed a patient care plan','examined a new treatment','explained the importance of sleep','tested a medical screening method','discussed disease prevention','improved community health services'],
'where':['at the medical centre','during the health conference','in the public health programme','at the local clinic','in the research hospital'],
'end':['Doctors encouraged people to follow healthy routines.','The findings may support better patient care.','The programme focuses on wellbeing and prevention.']},
'Travel': {
'who':['the travel group','international visitors','local tourists','the tour guide','the airline company'],
'action':['visited a historic museum','booked a coastal holiday','explored mountain villages','planned a cultural tour','discovered a scenic hiking route','arranged a family vacation','reviewed hotel services','travelled by train across the region'],
'where':['in the northern region','during the summer holiday','near the old city centre','across the beautiful countryside','at the seaside destination'],
'end':['Visitors enjoyed the local food and culture.','The journey offered beautiful views and new experiences.','Travel planning helped the group save time.']},
'Finance': {
'who':['market analysts','bank customers','financial advisers','the investment company','business owners'],
'action':['reviewed the monthly budget','compared investment options','reported higher market prices','opened a savings account','analysed company earnings','planned a business loan','discussed interest rates','tracked changes in currency values'],
'where':['in the financial market','at the central bank','during the business meeting','in the banking sector','for the annual financial report'],
'end':['The report highlighted changes in the economy.','Customers compared costs before making decisions.','The team focused on responsible money management.']},
'Education': {
'who':['university students','school teachers','the research department','the college administration','online learners'],
'action':['prepared for the final examination','joined a science workshop','submitted a research assignment','developed a learning plan','attended a computer science lecture','shared study materials','discussed classroom activities','completed an online course'],
'where':['at the university campus','during the academic semester','in the digital classroom','at the learning centre','for the education programme'],
'end':['The lesson helped students understand the topic.','Teachers encouraged active learning and discussion.','The course supports academic skills and knowledge.']}
}
rows=[]
for label, parts in DATA.items():
    for i in range(240):
        who=random.choice(parts['who']); act=random.choice(parts['action']); where=random.choice(parts['where']); end=random.choice(parts['end'])
        prefix=random.choice(['Today, ','Recently, ','This week, ','According to the report, ','During the programme, ',''])
        text=f'{prefix}{who} {act} {where}. {end}'
        rows.append({'text':text,'label':label})
random.shuffle(rows)
pd.DataFrame(rows).to_csv('topic-text-dataset.csv',index=False)
print('Created',len(rows),'rows')
