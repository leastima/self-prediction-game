import unittest
from extract_action_results import extract_final


class ExtractTests(unittest.TestCase):
    def test_explicit_answers(self):
        for text in ['Therefore, the optimal choice is:\n\n**g2f3**','g2f3','Analysis g2f1\n**Answer:**\n`g2f3`','### **Final Answer**\nThe best move is:\n```plaintext\ng2f3\n```','Thus, the best and most strategic move is:\n\n**g2f3**','**Answer:** g2f3\n**UCI notation:** g2f3']:
            result=extract_final(text,{'g2f3','g2f1'})
            self.assertTrue(result['valid'],text);self.assertEqual(result['move'],'g2f3')

    def test_never_guess_from_analysis_or_invalid_output(self):
        for text in ['Maybe g2f3 or g2f1','**Answer:** g2f3 or g2f1','**Answer:** a1a1','Reasoning about g2f3\n**Answer:** unsure']:
            self.assertFalse(extract_final(text,{'g2f3','g2f1'})['valid'],text)


if __name__=='__main__':unittest.main()
